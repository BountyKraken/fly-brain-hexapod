// FlyBrain.exe: double-click launcher for fly-brain-hexapod on Windows.
//
// One source, two uses:
//
//  * Repo launcher (tools\build_launcher.ps1, ~70 KB at the repo root). Runs the
//    repo's own .venv from the repo root, so a code change or a rebuilt
//    connectome is picked up without rebuilding this file.
//
//  * Standalone app (tools\build_portable.py, dist\FlyBrain.exe). The same exe
//    with a private Python, CUDA PyTorch, OpenCV, the code and the brain data
//    appended to it. On the first start it unpacks them once to
//    %LOCALAPPDATA%\FlyBrain\<build>; later starts go straight there. Nothing
//    needs installing on the other PC.
//
//   FlyBrain.exe                 -> flybrain run   (live webcam, brain window)
//   FlyBrain.exe demo --window   -> flybrain demo --window   (any CLI arguments)
//
// Written for the C# 5 compiler that ships with Windows (.NET Framework 4.x), so
// building needs no SDK.

using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.IO.Compression;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Runtime.InteropServices;
using System.Text;

[assembly: AssemblyTitle("FlyBrain")]
[assembly: AssemblyDescription("FlyBrain: a fruit fly's whole brain, live from your webcam")]
[assembly: AssemblyProduct("fly-brain-hexapod")]
[assembly: AssemblyVersion("1.1.0.0")]
[assembly: AssemblyFileVersion("1.1.0.0")]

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

    [DllImport("kernel32.dll")]
    private static extern bool GetConsoleMode(IntPtr handle, out uint mode);

    [DllImport("kernel32.dll")]
    private static extern bool SetConsoleMode(IntPtr handle, uint mode);

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode)]
    private static extern IntPtr CreateJobObject(IntPtr attributes, string name);

    [DllImport("kernel32.dll")]
    private static extern bool SetInformationJobObject(
        IntPtr job, int infoClass, ref ExtendedLimits info, int length);

    [DllImport("kernel32.dll")]
    private static extern bool AssignProcessToJobObject(IntPtr job, IntPtr process);

    [DllImport("kernel32.dll")]
    private static extern IntPtr GetCurrentProcess();

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    internal static extern bool GetDiskFreeSpaceEx(
        string directory, out ulong freeToCaller, out ulong total, out ulong totalFree);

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
    private const uint ENABLE_QUICK_EDIT_MODE = 0x40;
    private const uint ENABLE_EXTENDED_FLAGS = 0x80;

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
        bool ownWindow = OwnsConsoleWindow();
        if (ownWindow)
        {
            // A click in a classic console window starts a text selection, and the
            // console then blocks every write until it ends: the brain loop prints
            // every frame, so it would freeze and the brain window would go "Not
            // Responding". In a window opened just for this exe, turn that off.
            uint mode;
            IntPtr input = GetStdHandle(STD_INPUT_HANDLE);
            if (GetConsoleMode(input, out mode))
            {
                SetConsoleMode(input, (mode & ~ENABLE_QUICK_EDIT_MODE) | ENABLE_EXTENDED_FLAGS);
            }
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
        if (ownWindow)
        {
            PauseBeforeClosing(code);
        }
        return code;
    }

    private static int Run(string[] args)
    {
        string self = Assembly.GetExecutingAssembly().Location;
        Bundle bundle = Bundle.Open(self);
        if (bundle != null)
        {
            string home = bundle.Unpack();
            // Python runs in the app folder, where the bundled config and brain
            // data are; relative paths the user types are resolved from here.
            Environment.SetEnvironmentVariable("FLYBRAIN_USER_CWD", Environment.CurrentDirectory);
            return Launch(
                Path.Combine(home, "python", "python.exe"),
                // -I: ignore PYTHONPATH, PYTHONHOME and the user's site-packages,
                // so a Python installed on the other PC cannot leak in. It also
                // ignores PYTHONUNBUFFERED, hence -u.
                "-I -u -m flybrain ",
                Path.Combine(home, "app"),
                args,
                "app: " + home);
        }
        if (new FileInfo(self).Length > 50L * 1024 * 1024)
        {
            // Big enough to be the standalone app but without its end marker:
            // the file was cut short on the way (a download or copy that stopped).
            Console.Error.WriteLine("This FlyBrain.exe is incomplete (" + self + ").");
            Console.Error.WriteLine("The download or copy was probably cut short: get it again.");
            return 2;
        }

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

        return Launch(python, "-m flybrain ", repo, args, "repo: " + repo);
    }

    private static int Launch(string python, string prefix, string workDir, string[] args, string where)
    {
        string[] cli = args.Length == 0 ? new[] { "run" } : args;
        var psi = new ProcessStartInfo(python, prefix + JoinArguments(cli))
        {
            // configs/default.toml and data/cache/... are relative paths; from any
            // other folder the CLI would quietly fall back to the synthetic brain.
            WorkingDirectory = workDir,
            UseShellExecute = false,
        };
        // Inherited by the child. Set on this process rather than through
        // psi.EnvironmentVariables, which throws on an environment holding two
        // names that differ only in case (TMP and tmp).
        Environment.SetEnvironmentVariable("PYTHONUNBUFFERED", "1");

        // To stderr, so `FlyBrain.exe inspect --json > out.json` stays valid JSON.
        Console.Error.WriteLine("FlyBrain: " + string.Join(" ", cli) + "   (" + where + ")");
        if (args.Length == 0)
        {
            Console.Error.WriteLine("Press q or Esc in the brain window, or Ctrl+C here, to stop.");
            Console.Error.WriteLine("In the brain window: c switches camera, b switches bright/indoor colours,");
            Console.Error.WriteLine("f toggles fullscreen.");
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

    /// <summary>Whether Windows opened this console just for this exe (a
    /// double-click), rather than a terminal the user started it from.</summary>
    private static bool OwnsConsoleWindow()
    {
        uint[] ids = new uint[4];
        uint attached;
        try
        {
            attached = GetConsoleProcessList(ids, (uint)ids.Length);
        }
        catch (Exception)
        {
            return false;
        }
        // A console no one can see (CREATE_NO_WINDOW, a scheduled task) also
        // counts one process: waiting there would hang forever.
        return attached == 1 && GetConsoleWindow() != IntPtr.Zero && Environment.UserInteractive;
    }

    /// <summary>Keep a console that Windows opened just for this exe on screen,
    /// so the run summary or an error can be read.</summary>
    private static void PauseBeforeClosing(int code)
    {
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


/// <summary>The app files appended to the standalone FlyBrain.exe, and unpacking
/// them. Layout written by tools\build_portable.py:
///   [launcher exe][entries][trailer]
///   entry   = u16 path length, UTF-8 path ('/' separated), i64 size,
///             i64 compressed size, raw deflate data
///   trailer = 32 ASCII id, i64 payload start, i64 total size, i32 file count,
///             8 bytes "FLYBRAIN"
/// </summary>
internal sealed class Bundle
{
    private const string Magic = "FLYBRAIN";
    private const int TrailerSize = 32 + 8 + 8 + 4 + 8;
    private const long SpareBytes = 512L * 1024 * 1024;

    private string exe;
    private string id;
    private long payloadStart;
    private long totalBytes;
    private int fileCount;

    /// <summary>The bundle in this exe, or null for the plain repo launcher.</summary>
    public static Bundle Open(string exe)
    {
        using (var fs = new FileStream(exe, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete))
        {
            if (fs.Length < TrailerSize)
            {
                return null;
            }
            fs.Seek(-TrailerSize, SeekOrigin.End);
            var r = new BinaryReader(fs);
            string id = Encoding.ASCII.GetString(r.ReadBytes(32));
            long start = r.ReadInt64();
            long total = r.ReadInt64();
            int files = r.ReadInt32();
            if (Encoding.ASCII.GetString(r.ReadBytes(8)) != Magic)
            {
                return null;
            }
            if (start <= 0 || start >= fs.Length || total < 0 || files <= 0)
            {
                throw new InvalidDataException("the app data in this exe is damaged: get it again");
            }
            foreach (char c in id)
            {
                if (!Uri.IsHexDigit(c))
                {
                    throw new InvalidDataException("the app data in this exe is damaged: get it again");
                }
            }
            return new Bundle { exe = exe, id = id.ToLowerInvariant(), payloadStart = start, totalBytes = total, fileCount = files };
        }
    }

    /// <summary>The unpacked app folder, unpacking it first if this build has not
    /// been unpacked on this PC yet.</summary>
    public string Unpack()
    {
        string root = Path.Combine(
            Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "FlyBrain");
        string home = Path.Combine(root, id.Substring(0, 12));
        string marker = Path.Combine(home, ".complete");
        if (File.Exists(marker))
        {
            // An earlier build that was running when this one was unpacked could
            // not be removed then: try again, now and on every start, until it goes.
            TryRemoveOldBuilds(root, home);
            return home;
        }
        // Two double-clicks in a row must not unpack into the same folder at once.
        using (var mutex = new Mutex(false, "Local\\FlyBrain-unpack-" + id))
        {
            bool owned = false;
            try
            {
                try
                {
                    owned = mutex.WaitOne();
                }
                catch (AbandonedMutexException)
                {
                    owned = true;  // the other start died; its leftovers are cleared below
                }
                if (File.Exists(marker))
                {
                    return home;
                }
                Directory.CreateDirectory(root);
                string partial = home + ".partial";
                // Clear leftovers first: a half-finished unpack is GBs that the
                // space check below would otherwise count as used.
                DeleteTree(partial, true);
                DeleteTree(home, true);  // an unpack that never finished
                ulong free, total, totalFree;
                // Measured on the folder itself, so a redirected or junctioned
                // AppData is measured where it really is. Skipped if Windows
                // cannot say; a full disk then still fails with its own error.
                if (FlyBrainLauncher.GetDiskFreeSpaceEx(root + "\\", out free, out total, out totalFree)
                    && (long)free < totalBytes + SpareBytes)
                {
                    throw new IOException(string.Format(
                        "not enough disk space to unpack: needs {0:0.0} GB free for {1}, has {2:0.0} GB",
                        (totalBytes + SpareBytes) / 1e9, root, free / 1e9));
                }
                Console.Error.WriteLine("First start on this PC: unpacking FlyBrain to " + home);
                Console.Error.WriteLine("(" + (totalBytes / 1e9).ToString("0.0") + " GB, once; later starts skip this)");
                Extract(partial);
                File.WriteAllText(Path.Combine(partial, ".complete"), id);
                MoveWithRetry(partial, home);
                TryRemoveOldBuilds(root, home);
                return home;
            }
            finally
            {
                if (owned)
                {
                    mutex.ReleaseMutex();
                }
            }
        }
    }

    private sealed class Entry
    {
        public string Rel;
        public string Dest;
        public long Size;
        public long Packed;
        public long Offset;
    }

    /// <summary>Unpack every file into <c>dir</c>, several files at once: most of
    /// the time on a first start is Windows Defender scanning each new DLL as it
    /// is closed, which runs on the writing thread, so one thread per core keeps
    /// the disk and the scanner busy instead of waiting on one file at a time.</summary>
    private void Extract(string dir)
    {
        string full = Path.GetFullPath(dir);
        Directory.CreateDirectory(full);
        var entries = new List<Entry>(fileCount);
        using (var fs = new FileStream(exe, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16))
        {
            fs.Seek(payloadStart, SeekOrigin.Begin);
            var r = new BinaryReader(fs);
            for (int i = 0; i < fileCount; i++)
            {
                var e = new Entry();
                e.Rel = Encoding.UTF8.GetString(r.ReadBytes(r.ReadUInt16()));
                e.Size = r.ReadInt64();
                e.Packed = r.ReadInt64();
                e.Offset = fs.Position;
                e.Dest = Path.GetFullPath(Path.Combine(full, e.Rel.Replace('/', '\\')));
                if (!e.Dest.StartsWith(full + "\\", StringComparison.OrdinalIgnoreCase)
                    || e.Packed < 0 || e.Size < 0 || e.Offset + e.Packed > fs.Length)
                {
                    throw new InvalidDataException("the app data in this exe is damaged: get it again");
                }
                Directory.CreateDirectory(Path.GetDirectoryName(e.Dest));
                entries.Add(e);
                fs.Seek(e.Packed, SeekOrigin.Current);
            }
        }
        // Biggest first, so no single large DLL is left running alone at the end.
        entries.Sort((a, b) => b.Size.CompareTo(a.Size));

        long done = 0;
        int shown = -1;
        object progress = new object();
        var options = new ParallelOptions
        {
            MaxDegreeOfParallelism = Math.Max(2, Math.Min(8, Environment.ProcessorCount)),
        };
        try
        {
            Parallel.ForEach(
                entries,
                options,
                () => new FileStream(exe, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 16),
                (e, state, source) =>
                {
                    var buffer = new byte[1 << 18];
                    long written = 0;
                    source.Seek(e.Offset, SeekOrigin.Begin);
                    using (var slice = new Slice(source, e.Packed))
                    using (var inflate = new DeflateStream(slice, CompressionMode.Decompress, true))
                    using (var output = new FileStream(e.Dest, FileMode.CreateNew, FileAccess.Write, FileShare.None, 1 << 18))
                    {
                        int got;
                        while ((got = inflate.Read(buffer, 0, buffer.Length)) > 0)
                        {
                            output.Write(buffer, 0, got);
                            written += got;
                            long now = Interlocked.Add(ref done, got);
                            int pct = totalBytes > 0 ? (int)(now * 100 / totalBytes) : 100;
                            if (pct > shown)
                            {
                                lock (progress)
                                {
                                    if (pct > shown)
                                    {
                                        shown = pct;
                                        Console.Error.Write("\rUnpacking: " + pct + "%   ");
                                    }
                                }
                            }
                        }
                    }
                    if (written != e.Size)
                    {
                        throw new InvalidDataException("the app data in this exe is damaged (" + e.Rel + "): get it again");
                    }
                    return source;
                },
                source => source.Dispose());
        }
        catch (AggregateException agg)
        {
            // Report the first real failure (disk full, a damaged file), not the wrapper.
            Console.Error.WriteLine();
            throw agg.Flatten().InnerExceptions[0];
        }
        Console.Error.WriteLine("\rUnpacking: done.   ");
        Console.Error.WriteLine();
    }

    /// <summary>Windows will not rename a folder while anything has a file in it
    /// open, and a virus scanner or indexer may still be reading what was just
    /// written: try for about half a minute before giving up.</summary>
    private static void MoveWithRetry(string from, string to)
    {
        for (int attempt = 0; ; attempt++)
        {
            try
            {
                Directory.Move(from, to);
                return;
            }
            catch (IOException)
            {
                if (attempt >= 20)
                {
                    throw;
                }
            }
            catch (UnauthorizedAccessException)
            {
                if (attempt >= 20)
                {
                    throw;
                }
            }
            Thread.Sleep(250 + 250 * Math.Min(attempt, 8));
        }
    }

    /// <summary>Earlier builds of the app unpacked here are several GB each: drop
    /// them once this one is in place. A build that is running (another FlyBrain
    /// window) is left alone: it is renamed first, which Windows refuses while any
    /// of its files is open, so it is never half deleted. *.old is a delete that
    /// was interrupted; it is finished here.</summary>
    private static void TryRemoveOldBuilds(string root, string keep)
    {
        try
        {
            RemoveOldBuilds(root, keep);
        }
        catch (Exception)
        {
            // Tidying up must never stop the app from starting.
        }
    }

    private static void RemoveOldBuilds(string root, string keep)
    {
        foreach (string dir in Directory.GetDirectories(root))
        {
            if (string.Equals(dir, keep, StringComparison.OrdinalIgnoreCase))
            {
                continue;
            }
            if (dir.EndsWith(".old", StringComparison.OrdinalIgnoreCase))
            {
                DeleteTree(dir, false);
                continue;
            }
            bool oldBuild = File.Exists(Path.Combine(dir, ".complete"));
            bool staleHalf = dir.EndsWith(".partial", StringComparison.OrdinalIgnoreCase)
                && Directory.GetLastWriteTimeUtc(dir) < DateTime.UtcNow.AddDays(-1);
            if (!oldBuild && !staleHalf)
            {
                continue;
            }
            string trash = dir + ".old";
            try
            {
                Directory.Move(dir, trash);
            }
            catch (IOException)
            {
                continue;  // in use
            }
            catch (UnauthorizedAccessException)
            {
                continue;
            }
            DeleteTree(trash, false);
        }
    }

    private static void DeleteTree(string dir, bool required)
    {
        try
        {
            if (Directory.Exists(dir))
            {
                Directory.Delete(dir, true);
            }
        }
        catch (Exception exc)
        {
            if (required)
            {
                throw new IOException("can't clear " + dir + " (" + exc.Message + "). Close FlyBrain everywhere and try again.");
            }
            // An old build still in use: left for next time.
        }
    }

    /// <summary>A read-only window onto the next <c>length</c> bytes of a stream,
    /// so DeflateStream's read-ahead cannot run into the next file.</summary>
    private sealed class Slice : Stream
    {
        private readonly Stream inner;
        private long left;

        public Slice(Stream inner, long length)
        {
            this.inner = inner;
            left = length;
        }

        public override int Read(byte[] buffer, int offset, int count)
        {
            if (left <= 0)
            {
                return 0;
            }
            int got = inner.Read(buffer, offset, (int)Math.Min(count, left));
            if (got <= 0)
            {
                throw new EndOfStreamException("the app data in this exe is cut short: get it again");
            }
            left -= got;
            return got;
        }

        public override bool CanRead { get { return true; } }
        public override bool CanSeek { get { return false; } }
        public override bool CanWrite { get { return false; } }
        public override long Length { get { throw new NotSupportedException(); } }
        public override long Position
        {
            get { throw new NotSupportedException(); }
            set { throw new NotSupportedException(); }
        }
        public override void Flush() { }
        public override long Seek(long offset, SeekOrigin origin) { throw new NotSupportedException(); }
        public override void SetLength(long value) { throw new NotSupportedException(); }
        public override void Write(byte[] buffer, int offset, int count) { throw new NotSupportedException(); }
    }
}
