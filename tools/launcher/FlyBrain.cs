// FlyBrain.exe: double-click launcher for the fly-brain-hexapod repo on Windows.
//
// It is not a frozen copy of the app. It runs the repo's own .venv, from the repo
// root, so a code change or a rebuilt connectome is picked up without rebuilding
// this file, and it stays a few kilobytes instead of the 3 GB a bundled CUDA
// PyTorch would take (and unpack to %TEMP% on every start).
//
//   FlyBrain.exe                 -> flybrain run   (live webcam, brain window)
//   FlyBrain.exe demo --window   -> flybrain demo --window   (any CLI arguments)
//
// Build with tools\build_launcher.ps1. Written for the C# 5 compiler that ships
// with Windows (.NET Framework 4.x), so building needs no SDK.

using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;

[assembly: AssemblyTitle("FlyBrain")]
[assembly: AssemblyDescription("Runs the fly-brain-hexapod spiking brain from this repo")]
[assembly: AssemblyProduct("fly-brain-hexapod")]
[assembly: AssemblyVersion("1.0.0.0")]
[assembly: AssemblyFileVersion("1.0.0.0")]

internal static class FlyBrainLauncher
{
    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern uint GetConsoleProcessList(uint[] processList, uint processCount);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetConsoleWindow();

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetStdHandle(int handle);

    [DllImport("kernel32.dll")]
    private static extern bool FlushConsoleInputBuffer(IntPtr handle);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateJobObject(IntPtr attributes, string name);

    [DllImport("kernel32.dll")]
    private static extern bool SetInformationJobObject(
        IntPtr job, int infoClass, ref ExtendedLimits info, int length);

    [DllImport("kernel32.dll")]
    private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [StructLayout(LayoutKind.Sequential)]
    private struct BasicLimits
    {
        public long PerProcessUserTimeLimit;
        public long PerJobUserTimeLimit;
        public uint LimitFlags;
        public UIntPtr MinimumWorkingSetSize;
        public UIntPtr MaximumWorkingSetSize;
        public uint ActiveProcessLimit;
        public UIntPtr Affinity;
        public uint PriorityClass;
        public uint SchedulingClass;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct IoCounters
    {
        public ulong ReadOperationCount, WriteOperationCount, OtherOperationCount;
        public ulong ReadTransferCount, WriteTransferCount, OtherTransferCount;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct ExtendedLimits
    {
        public BasicLimits Basic;
        public IoCounters Io;
        public UIntPtr ProcessMemoryLimit, JobMemoryLimit, PeakProcessMemoryUsed, PeakJobMemoryUsed;
    }

    private const int JobObjectExtendedLimitInformation = 9;
    private const uint JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x2000;
    private const int STD_INPUT_HANDLE = -10;

    private static volatile bool childRunning;

    // Held for the life of the process; Windows closes it when this exe ends,
    // however it ends, and that kills everything started under it.
    private static IntPtr job;

    private static int Main(string[] args)
    {
        try
        {
            Console.Title = "FlyBrain";
        }
        catch (IOException)
        {
            // No console (a detached start): the title is cosmetic.
        }
        int code;
        try
        {
            code = Run(args);
        }
        catch (Exception exc)
        {
            Console.Error.WriteLine();
            Console.Error.WriteLine("FlyBrain could not start: " + exc.Message);
            code = 1;
        }
        PauseIfOwnWindow(code);
        return code;
    }

    private static int Run(string[] args)
    {
        string exeDir = AppDomain.CurrentDomain.BaseDirectory;
        string repo = FindRepo(exeDir);
        if (repo == null)
        {
            Console.Error.WriteLine("Can't find the fly-brain-hexapod repo from " + exeDir);
            Console.Error.WriteLine("Keep FlyBrain.exe in the repo folder (next to pyproject.toml).");
            return 2;
        }

        string python = Path.Combine(repo, ".venv", "Scripts", "python.exe");
        if (!File.Exists(python))
        {
            Console.Error.WriteLine("No Python environment at " + python);
            Console.Error.WriteLine("Set it up once from the repo folder (see README, Quick start):");
            Console.Error.WriteLine("  py -m venv .venv");
            Console.Error.WriteLine("  .venv\\Scripts\\pip install torch --index-url https://download.pytorch.org/whl/cu132");
            Console.Error.WriteLine("  .venv\\Scripts\\pip install -e \".[vision]\"");
            return 2;
        }

        string[] cli = args.Length == 0 ? new[] { "run" } : args;
        var psi = new ProcessStartInfo(python, "-m flybrain " + JoinArguments(cli))
        {
            // configs/default.toml and data/cache/... are relative paths; from any
            // other folder the CLI would quietly fall back to the synthetic brain.
            WorkingDirectory = repo,
            UseShellExecute = false,
        };
        // Inherited by the child. Set on this process rather than through
        // psi.EnvironmentVariables, which throws on an environment holding two
        // names that differ only in case (TMP and tmp).
        Environment.SetEnvironmentVariable("PYTHONUNBUFFERED", "1");

        // To stderr, so `FlyBrain.exe inspect --json > out.json` stays valid JSON.
        Console.Error.WriteLine("FlyBrain: " + string.Join(" ", cli) + "   (repo: " + repo + ")");
        if (args.Length == 0)
        {
            Console.Error.WriteLine("Press q or Esc in the brain window, or Ctrl+C here, to stop.");
        }
        Console.Error.WriteLine();

        // If this exe is killed on its own (Task Manager, a timeout), take Python
        // down with it; otherwise the brain would keep running unseen, holding the
        // webcam. Best effort: some hosts put us in a job that refuses this.
        KillChildrenWithThisProcess();

        // Ctrl+C reaches the Python child too (same console). Let it shut down and
        // print its run summary instead of this process dying under it.
        Console.CancelKeyPress += (sender, e) => { if (childRunning) e.Cancel = true; };
        childRunning = true;
        using (Process child = Process.Start(psi))
        {
            child.WaitForExit();
            childRunning = false;
            return child.ExitCode;
        }
    }

    private static void KillChildrenWithThisProcess()
    {
        try
        {
            job = CreateJobObject(IntPtr.Zero, null);
            if (job == IntPtr.Zero)
            {
                return;
            }
            var info = new ExtendedLimits();
            info.Basic.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            if (SetInformationJobObject(job, JobObjectExtendedLimitInformation, ref info, Marshal.SizeOf(info)))
            {
                // This process joins the job, so every process it starts from now
                // on is in it too: no window between Process.Start and assigning.
                AssignProcessToJobObject(job, GetCurrentProcess());
            }
        }
        catch (Exception)
        {
            // Not fatal: the run works the same, it just is not cleaned up on a kill.
        }
    }

    /// <summary>The folder holding pyproject.toml and src\flybrain, from the exe's
    /// folder or up to three levels above it (so a copy in dist\ also works).</summary>
    private static string FindRepo(string start)
    {
        DirectoryInfo dir = new DirectoryInfo(start);
        for (int i = 0; i < 4 && dir != null; i++, dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, "pyproject.toml"))
                && Directory.Exists(Path.Combine(dir.FullName, "src", "flybrain")))
            {
                string full = dir.FullName;
                // "C:\repo\" -> "C:\repo", but leave a drive root ("C:\") whole.
                return full.Length > 3 ? full.TrimEnd('\\', '/') : full;
            }
        }
        return null;
    }

    /// <summary>Keep a console that Windows opened just for this exe (a double-click)
    /// on screen, so the run summary or an error can be read. A terminal the user
    /// started it from is left alone.</summary>
    private static void PauseIfOwnWindow(int code)
    {
        uint[] ids = new uint[4];
        uint attached;
        try
        {
            attached = GetConsoleProcessList(ids, (uint)ids.Length);
        }
        catch (Exception)
        {
            return;
        }
        // A console no one can see (CREATE_NO_WINDOW, a scheduled task) also
        // counts one process: waiting there would hang forever.
        if (attached != 1 || GetConsoleWindow() == IntPtr.Zero || !Environment.UserInteractive)
        {
            return;
        }
        // Drop Enter presses typed into the console during the run, or the
        // prompt below would take one and close the window straight away.
        FlushConsoleInputBuffer(GetStdHandle(STD_INPUT_HANDLE));
        Console.WriteLine();
        Console.Write(code == 0 ? "Done. Press Enter to close." : "Exited with code " + code + ". Press Enter to close.");
        Console.ReadLine();
    }

    /// <summary>Quote arguments the way CommandLineToArgvW / the MS C runtime
    /// splits them back apart.</summary>
    private static string JoinArguments(string[] args)
    {
        var sb = new StringBuilder();
        foreach (string arg in args)
        {
            if (sb.Length > 0)
            {
                sb.Append(' ');
            }
            if (arg.Length > 0 && arg.IndexOfAny(new[] { ' ', '\t', '\n', '\v', '"' }) < 0)
            {
                sb.Append(arg);
                continue;
            }
            sb.Append('"');
            int backslashes = 0;
            foreach (char c in arg)
            {
                if (c == '\\')
                {
                    backslashes++;
                    continue;
                }
                if (c == '"')
                {
                    sb.Append('\\', backslashes * 2 + 1);
                }
                else
                {
                    sb.Append('\\', backslashes);
                }
                backslashes = 0;
                sb.Append(c);
            }
            sb.Append('\\', backslashes * 2);
            sb.Append('"');
        }
        return sb.ToString();
    }
}
