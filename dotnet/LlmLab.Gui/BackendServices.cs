using System.ComponentModel;
using System.Diagnostics;
using System.IO;
using System.Text;

namespace LlmLab.Gui;

internal static class ProjectLocator
{
    public static string FindRoot()
    {
        string[] starts = { Environment.CurrentDirectory, AppContext.BaseDirectory };
        foreach (string start in starts)
        {
            DirectoryInfo? directory = new DirectoryInfo(Path.GetFullPath(start));
            for (int depth = 0; depth < 10 && directory is not null; ++depth)
            {
                if (File.Exists(Path.Combine(directory.FullName, "run.py")) &&
                    Directory.Exists(Path.Combine(directory.FullName, "src", "llm_lab")))
                    return directory.FullName;
                directory = directory.Parent;
            }
        }

        throw new DirectoryNotFoundException(
            "无法定位 LLM Lab 项目根目录。请将 dotnet/LlmLab.Gui 保留在项目目录中。");
    }
}

internal static class BackendProcessRunner
{
    public static async Task<int> RunAsync(
        string fileName,
        IEnumerable<string> arguments,
        string workingDirectory,
        bool isPython,
        Action<string> onOutput,
        Action<StreamWriter>? onStarted,
        CancellationToken cancellationToken)
    {
        var startInfo = new ProcessStartInfo
        {
            FileName = fileName,
            WorkingDirectory = workingDirectory,
            UseShellExecute = false,
            RedirectStandardInput = true,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            StandardInputEncoding = new UTF8Encoding(false),
            StandardOutputEncoding = Encoding.UTF8,
            StandardErrorEncoding = Encoding.UTF8,
            CreateNoWindow = true,
        };
        foreach (string argument in arguments) startInfo.ArgumentList.Add(argument);

        if (isPython)
        {
            startInfo.Environment["PYTHONUNBUFFERED"] = "1";
            startInfo.Environment["PYTHONIOENCODING"] = "utf-8";
        }
        else
        {
            startInfo.Environment["LLM_PROGRESS"] = "1";
        }

        using var process = new Process { StartInfo = startInfo, EnableRaisingEvents = true };
        process.OutputDataReceived += (_, eventArgs) =>
        {
            if (eventArgs.Data is not null) onOutput(eventArgs.Data);
        };
        process.ErrorDataReceived += (_, eventArgs) =>
        {
            if (eventArgs.Data is not null) onOutput(eventArgs.Data);
        };

        using var cancellationRegistration =
            cancellationToken.Register(() => KillProcessTree(process));
        if (!process.Start()) throw new InvalidOperationException("后端进程未能启动。");

        process.BeginOutputReadLine();
        process.BeginErrorReadLine();
        onStarted?.Invoke(process.StandardInput);
        if (cancellationToken.IsCancellationRequested) KillProcessTree(process);

        await process.WaitForExitAsync(CancellationToken.None).ConfigureAwait(false);
        // 同步等待一次，确保异步输出事件也已全部排空。
        process.WaitForExit();
        return process.ExitCode;
    }

    private static void KillProcessTree(Process process)
    {
        try
        {
            if (!process.HasExited) process.Kill(entireProcessTree: true);
        }
        catch (InvalidOperationException)
        {
            // 进程尚未启动或已经退出。
        }
        catch (Win32Exception)
        {
            // 退出与取消同时发生时，进程句柄可能已失效。
        }
    }
}
