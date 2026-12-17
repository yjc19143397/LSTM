using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Text.RegularExpressions;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Media;
using Microsoft.Win32;

namespace LlmLab.Gui;

public partial class MainWindow : Window
{
    private static readonly Regex PercentRegex = new(
        @"(?<!\d)(100(?:\.0+)?|\d{1,2}(?:\.\d+)?)%",
        RegexOptions.Compiled | RegexOptions.CultureInvariant);
    private const int MaxLogCharacters = 1_000_000;

    private readonly string _projectRoot;
    private AdvancedOptions _pythonOptions = new();
    private AdvancedOptions _cudaOptions = new();
    private CancellationTokenSource? _cancellation;
    private StreamWriter? _processInput;
    private string _defaultCheckpoint = "";
    private long _lastProgressTimestamp;
    private bool _ready;
    private bool _running;
    private bool _closeAfterRun;
    private bool _activeInteractive;
    private bool _sendingInput;

    public MainWindow()
    {
        InitializeComponent();
        _projectRoot = ProjectLocator.FindRoot();
        _ready = true;
        RefreshOptions();
    }

    private bool IsPython => BackendCombo.SelectedIndex == 0;
    private string SelectedModel =>
        (ModelCombo.SelectedItem as ComboBoxItem)?.Content as string ?? "char-lstm";
    private AdvancedOptions CurrentOptions => IsPython ? _pythonOptions : _cudaOptions;

    private void RefreshOptions()
    {
        if (!_ready) return;

        bool isPython = IsPython;
        bool isTransformer = SelectedModel == "transformer";
        CorpusCombo.Items.Clear();
        CorpusCombo.Items.Add(isTransformer ? "shakespeare" : "poetry");
        CorpusCombo.Items.Add("nltk-words");
        CorpusCombo.SelectedIndex = 0;

        BackendHintText.Text = isPython
            ? "调用 run.py，使用高级参数中的 Python 解释器与 PyTorch 设备。"
            : "调用 cuda/build/llm_cuda.exe，使用本机 NVIDIA CUDA。";

        UpdateDefaultCheckpoint();
        UpdateCorpusAvailability();
        UpdateAdvancedSummary();
    }

    private void UpdateDefaultCheckpoint()
    {
        string extension = IsPython ? ".pt" : ".cclm";
        string fileName = SelectedModel == "transformer" ? "transformer" : "char_lstm";
        string path = Path.Combine(_projectRoot, "checkpoints", fileName + extension);
        if (string.IsNullOrWhiteSpace(CheckpointText.Text) || CheckpointText.Text == _defaultCheckpoint)
            CheckpointText.Text = path;
        _defaultCheckpoint = path;
    }

    private void UpdateCorpusAvailability()
    {
        if (!_ready) return;
        bool customEnabled = !IsPython || SelectedModel == "transformer";
        bool hasCustomData = customEnabled && !string.IsNullOrWhiteSpace(CurrentOptions.CustomDataPath);
        CorpusCombo.IsEnabled = !hasCustomData;
    }

    private void UpdateAdvancedSummary()
    {
        if (!_ready) return;
        AdvancedOptions options = CurrentOptions;
        string modelSummary = SelectedModel == "transformer"
            ? $"{options.LayerCount} 层 / {options.HeadCount} 头 / {options.EmbeddingSize} 维，上下文 {options.BlockSize}，批大小 {options.BatchSize}"
            : IsPython
                ? options.Scratch ? "手写 MyLSTM" : "PyTorch nn.LSTM"
                : "CUDA 手写 LSTM";
        string deviceSummary = IsPython ? options.Device : "CUDA";
        string interactiveSummary = options.Interactive ? "，交互模式" : "";
        string dataSummary = !string.IsNullOrWhiteSpace(options.CustomDataPath) &&
                             (!IsPython || SelectedModel == "transformer")
            ? "，自定义语料"
            : "";
        AdvancedSummaryText.Text =
            $"{deviceSummary} · {modelSummary} · 温度 {options.Temperature:0.########} · Top-k {options.TopK}{dataSummary}{interactiveSummary}";
    }

    private void BackendOrModelChanged(object sender, SelectionChangedEventArgs e)
    {
        RefreshOptions();
    }

    private void OpenAdvancedOptions(object sender, RoutedEventArgs e)
    {
        if (_running) return;
        bool isPython = IsPython;
        var dialog = new AdvancedOptionsWindow(
            _projectRoot, isPython, SelectedModel == "transformer", CurrentOptions)
        {
            Owner = this,
        };
        if (dialog.ShowDialog() != true) return;
        if (isPython) _pythonOptions = dialog.Options;
        else _cudaOptions = dialog.Options;
        UpdateCorpusAvailability();
        UpdateAdvancedSummary();
        SetStatus("高级参数已更新", Color.FromRgb(37, 99, 235));
    }

    private void ApplyQuickPreset(object sender, RoutedEventArgs e)
    {
        if (_running) return;
        if (SelectedModel != "transformer")
        {
            MessageBox.Show(this, "快速试跑预设仅适用于 Transformer，请先切换模型。",
                "快速试跑", MessageBoxButton.OK, MessageBoxImage.Information);
            return;
        }
        CurrentOptions.ApplyQuickPreset();
        UpdateAdvancedSummary();
        SetStatus("已填入快速试跑参数", Color.FromRgb(37, 99, 235));
    }

    private void ResetAdvancedOptions(object sender, RoutedEventArgs e)
    {
        if (_running) return;
        CurrentOptions.Reset();
        UpdateCorpusAvailability();
        UpdateAdvancedSummary();
        SetStatus("已恢复当前后端的默认高级参数", Color.FromRgb(100, 116, 139));
    }

    private void OpenProjectDirectory(object sender, RoutedEventArgs e)
    {
        Process.Start(new ProcessStartInfo
        {
            FileName = "explorer.exe",
            Arguments = "\"" + _projectRoot + "\"",
            UseShellExecute = true,
        });
    }

    private void ExitApplication(object sender, RoutedEventArgs e)
    {
        Close();
    }

    private void ShowUsage(object sender, RoutedEventArgs e)
    {
        MessageBox.Show(this,
            "主界面用于选择后端、模型、语料、步数、提示词和权重。\n\n" +
            "“设置 → 高级参数”提供设备、采样、多提示词、交互模式、自定义语料、BPE 和模型结构参数。\n" +
            "快速试跑只填入一组 Transformer 小模型参数，填入后仍可自由修改。\n\n" +
            "训练步数设为 0 并加载已有权重可只生成。启用交互模式后，可在日志下方持续输入提示词；空行或 exit/quit 退出。",
            "使用说明", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void ShowAbout(object sender, RoutedEventArgs e)
    {
        MessageBox.Show(this,
            $"LLM Lab Studio 0.8.0\n.NET 11 WPF 前端\n\n项目目录：\n{_projectRoot}\n\n" +
            "训练与生成由项目现有 Python / CUDA 命令行后端执行。",
            "关于 LLM Lab Studio", MessageBoxButton.OK, MessageBoxImage.Information);
    }

    private void BrowseCheckpoint(object sender, RoutedEventArgs e)
    {
        string extension = IsPython ? ".pt" : ".cclm";
        var dialog = new SaveFileDialog
        {
            Title = "选择权重保存路径",
            Filter = WeightFilter(),
            DefaultExt = extension,
            AddExtension = true,
            FileName = CheckpointText.Text,
        };
        if (dialog.ShowDialog(this) == true) CheckpointText.Text = dialog.FileName;
    }

    private void BrowseLoad(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "选择要加载的权重",
            Filter = WeightFilter(),
            FileName = LoadText.Text,
        };
        if (dialog.ShowDialog(this) == true) LoadText.Text = dialog.FileName;
    }

    private string WeightFilter()
    {
        return IsPython
            ? "PyTorch 权重 (*.pt)|*.pt|所有文件 (*.*)|*.*"
            : "CUDA 权重 (*.cclm)|*.cclm|所有文件 (*.*)|*.*";
    }

    private async void StartRun(object sender, RoutedEventArgs e)
    {
        if (_running || !TryBuildLaunch(out string fileName, out List<string> arguments, out int steps))
            return;

        _running = true;
        _closeAfterRun = false;
        _lastProgressTimestamp = 0;
        _activeInteractive = CurrentOptions.Interactive;
        _processInput = null;
        var cancellation = new CancellationTokenSource();
        _cancellation = cancellation;
        SetRunning(true);

        LogText.Text = "";
        RunProgress.Value = 0;
        RunProgress.IsIndeterminate = true;
        ProgressText.Text = steps == 0 ? "生成中" : "等待进度";
        SetStatus(steps == 0 ? "正在生成" : "正在训练并生成", Color.FromRgb(37, 99, 235));
        AppendLog("运行命令：");
        AppendLog(QuoteForDisplay(fileName) + " " + string.Join(" ", arguments.Select(QuoteForDisplay)));
        AppendLog("");

        try
        {
            int exitCode = await BackendProcessRunner.RunAsync(
                fileName, arguments, _projectRoot, IsPython, HandleOutput,
                writer => _processInput = writer, cancellation.Token);
            RunProgress.IsIndeterminate = false;
            if (cancellation.IsCancellationRequested)
            {
                SetStatus("已取消", Color.FromRgb(100, 116, 139));
                ProgressText.Text = "已取消";
                AppendLog("任务已取消，后端进程及其子进程均已结束。");
            }
            else if (exitCode == 0)
            {
                RunProgress.Value = 100;
                ProgressText.Text = "100%";
                SetStatus("运行完成", Color.FromRgb(22, 163, 74));
                AppendLog("进程正常结束，退出码：0。");
            }
            else
            {
                ProgressText.Text = "失败";
                SetStatus("运行失败", Color.FromRgb(220, 38, 38));
                AppendLog($"进程异常结束，退出码：{exitCode}。");
            }
        }
        catch (Exception exception)
        {
            RunProgress.IsIndeterminate = false;
            ProgressText.Text = "错误";
            SetStatus("启动或运行失败", Color.FromRgb(220, 38, 38));
            AppendLog("错误：" + exception.Message);
        }
        finally
        {
            _running = false;
            _activeInteractive = false;
            _processInput = null;
            InteractiveInputText.Text = "";
            SetRunning(false);
            cancellation.Dispose();
            if (ReferenceEquals(_cancellation, cancellation)) _cancellation = null;
            if (_closeAfterRun) Close();
        }
    }

    private void CancelRun(object sender, RoutedEventArgs e)
    {
        RequestCancel();
    }

    private void RequestCancel()
    {
        if (!_running || _cancellation is null) return;
        CancelButton.IsEnabled = false;
        SetStatus("正在取消", Color.FromRgb(217, 119, 6));
        _cancellation.Cancel();
    }

    private void SetRunning(bool running)
    {
        SettingsPanel.IsEnabled = !running;
        AdvancedButton.IsEnabled = !running;
        SettingsMenu.IsEnabled = !running;
        StartButton.IsEnabled = !running;
        CancelButton.IsEnabled = running;
        InteractivePanel.Visibility = running && _activeInteractive
            ? Visibility.Visible
            : Visibility.Collapsed;
    }

    private async void SendInteractiveInput(object sender, RoutedEventArgs e)
    {
        await SendInputAsync();
    }

    private async void InteractiveInputKeyDown(object sender, KeyEventArgs e)
    {
        if (e.Key != Key.Enter) return;
        e.Handled = true;
        await SendInputAsync();
    }

    private async Task SendInputAsync()
    {
        if (!_running || !_activeInteractive || _sendingInput) return;
        if (_processInput is null)
        {
            AppendLog("后端尚未完成启动，请稍后再发送交互输入。");
            return;
        }

        _sendingInput = true;
        SendInputButton.IsEnabled = false;
        string text = InteractiveInputText.Text;
        try
        {
            await _processInput.WriteLineAsync(text);
            await _processInput.FlushAsync();
            AppendLog("交互输入 > " + (text.Length == 0 ? "（空行）" : text));
            InteractiveInputText.Text = "";
        }
        catch (Exception exception) when (exception is IOException or ObjectDisposedException or InvalidOperationException)
        {
            AppendLog("交互输入发送失败：" + exception.Message);
        }
        finally
        {
            _sendingInput = false;
            SendInputButton.IsEnabled = _running && _activeInteractive;
        }
    }

    private void SetStatus(string text, Color color)
    {
        StatusText.Text = text;
        StatusDot.Fill = new SolidColorBrush(color);
    }

    private void HandleOutput(string line)
    {
        if (TryParseProgress(line, out double percent))
        {
            long now = Stopwatch.GetTimestamp();
            long previous = Interlocked.Read(ref _lastProgressTimestamp);
            if (percent < 100.0 && now - previous < Stopwatch.Frequency / 20) return;
            Interlocked.Exchange(ref _lastProgressTimestamp, now);
            Dispatcher.InvokeAsync(() =>
            {
                RunProgress.IsIndeterminate = false;
                RunProgress.Value = percent;
                ProgressText.Text = percent.ToString("0.#", CultureInfo.CurrentCulture) + "%";
            });
            return;
        }

        Dispatcher.InvokeAsync(() => AppendLog(line));
    }

    private static bool TryParseProgress(string line, out double percent)
    {
        percent = 0.0;
        if (!line.Contains("ETA", StringComparison.OrdinalIgnoreCase) &&
            !line.Contains("%|", StringComparison.Ordinal) &&
            !line.Contains("it/s", StringComparison.Ordinal) &&
            !line.Contains("s/it", StringComparison.Ordinal))
            return false;

        Match match = PercentRegex.Match(line);
        if (!match.Success || !double.TryParse(
                match.Groups[1].Value, NumberStyles.Float, CultureInfo.InvariantCulture, out percent))
            return false;
        return percent >= 0.0 && percent <= 100.0;
    }

    private void AppendLog(string line)
    {
        if (LogText.Text.Length + line.Length + 2 > MaxLogCharacters)
        {
            string current = LogText.Text;
            LogText.Text = current.Substring(current.Length - MaxLogCharacters / 2);
        }
        LogText.AppendText(line + Environment.NewLine);
        LogText.ScrollToEnd();
    }

    private static string QuoteForDisplay(string argument)
    {
        return argument.Any(char.IsWhiteSpace) || argument.Contains('"')
            ? "\"" + argument.Replace("\"", "\\\"") + "\""
            : argument;
    }

    private bool TryBuildLaunch(
        out string fileName, out List<string> arguments, out int steps)
    {
        fileName = "";
        arguments = new List<string>();
        steps = 0;
        bool isPython = IsPython;
        string model = SelectedModel;
        AdvancedOptions options = CurrentOptions;

        if (!TryReadInt(StepsText, "训练步数", 0, out steps) ||
            !TryReadInt(MaxTokensText, "最大生成长度", 0, out int maxTokens))
            return false;

        string checkpoint = ResolveProjectPath(CheckpointText.Text.Trim());
        if (checkpoint.Length == 0)
        {
            ShowValidation(CheckpointText, "请填写权重保存路径。");
            return false;
        }

        string customData = ResolveProjectPath(options.CustomDataPath.Trim());
        bool customEnabled = !isPython || model == "transformer";
        if (customEnabled && customData.Length > 0 && !File.Exists(customData))
        {
            ShowValidation(AdvancedButton, "自定义语料文件不存在，请在高级参数中重新选择。");
            return false;
        }

        string load = ResolveProjectPath(LoadText.Text.Trim());
        if (load.Length > 0 && !File.Exists(load))
        {
            ShowValidation(LoadText, "要加载的权重文件不存在。");
            return false;
        }

        if (isPython)
        {
            fileName = options.PythonPath.Trim();
            if (fileName.Length == 0)
            {
                ShowValidation(AdvancedButton, "请在高级参数中填写 Python 解释器路径或命令名。");
                return false;
            }
            if (Path.IsPathRooted(fileName) || fileName.Contains('/') || fileName.Contains('\\'))
            {
                fileName = ResolveProjectPath(fileName);
                if (!File.Exists(fileName))
                {
                    ShowValidation(AdvancedButton, "Python 解释器路径不存在；命令名会从 PATH 查找。");
                    return false;
                }
            }
            arguments.Add(Path.Combine(_projectRoot, "run.py"));
        }
        else
        {
            fileName = Path.Combine(_projectRoot, "cuda", "build", "llm_cuda.exe");
            if (!File.Exists(fileName))
            {
                MessageBox.Show(this,
                    "未找到 cuda/build/llm_cuda.exe。请先运行 cuda/build.bat 构建 CUDA 后端。",
                    "CUDA 后端不可用", MessageBoxButton.OK, MessageBoxImage.Warning);
                return false;
            }
        }

        arguments.Add(model);
        arguments.Add("--steps");
        arguments.Add(steps.ToString(CultureInfo.InvariantCulture));
        arguments.Add("--max-new-tokens");
        arguments.Add(maxTokens.ToString(CultureInfo.InvariantCulture));
        arguments.Add("--temperature");
        arguments.Add(options.Temperature.ToString("0.########", CultureInfo.InvariantCulture));
        arguments.Add("--top-k");
        arguments.Add(options.TopK.ToString(CultureInfo.InvariantCulture));
        if (isPython)
        {
            arguments.Add("--device");
            arguments.Add(options.Device);
            if (model == "char-lstm" && options.Scratch) arguments.Add("--scratch");
            if (options.IntelNpu) arguments.Add("--intel-npu");
        }

        if (model == "transformer")
        {
            arguments.AddRange(new[]
            {
                "--n-layer", options.LayerCount.ToString(CultureInfo.InvariantCulture),
                "--n-head", options.HeadCount.ToString(CultureInfo.InvariantCulture),
                "--n-embd", options.EmbeddingSize.ToString(CultureInfo.InvariantCulture),
                "--block-size", options.BlockSize.ToString(CultureInfo.InvariantCulture),
                "--batch-size", options.BatchSize.ToString(CultureInfo.InvariantCulture),
                "--vocab-size", options.VocabularySize.ToString(CultureInfo.InvariantCulture),
                "--bpe-chars", options.BpeCharacters.ToString(CultureInfo.InvariantCulture),
                "--bpe-extra", options.BpeExtra,
            });
            if (options.RetrainBpe) arguments.Add("--retrain-bpe");
        }

        if (customEnabled && customData.Length > 0)
        {
            arguments.Add("--data");
            arguments.Add(customData);
        }
        else
        {
            arguments.Add("--corpus");
            arguments.Add(CorpusCombo.SelectedItem as string ?? (model == "transformer" ? "shakespeare" : "poetry"));
        }

        if (!string.IsNullOrWhiteSpace(PromptText.Text))
        {
            arguments.Add("--prompt");
            arguments.Add(PromptText.Text);
        }
        string[] additionalPrompts = options.AdditionalPrompts.Split(
            new[] { "\r\n", "\r", "\n" }, StringSplitOptions.None);
        foreach (string prompt in additionalPrompts)
        {
            if (prompt.Length == 0) continue;
            arguments.Add("--prompt");
            arguments.Add(prompt);
        }

        arguments.Add("--checkpoint");
        arguments.Add(checkpoint);
        if (load.Length > 0)
        {
            arguments.Add("--load");
            arguments.Add(load);
        }
        if (options.Interactive) arguments.Add("--interactive");
        return true;
    }

    private string ResolveProjectPath(string path)
    {
        if (path.Length == 0 || Path.IsPathRooted(path)) return path;
        return Path.Combine(_projectRoot, path);
    }

    private bool TryReadInt(TextBox textBox, string name, int minimum, out int value)
    {
        if (!int.TryParse(textBox.Text.Trim(), NumberStyles.Integer, CultureInfo.CurrentCulture, out value) ||
            value < minimum)
        {
            ShowValidation(textBox, $"{name}必须是大于或等于 {minimum} 的整数。");
            value = 0;
            return false;
        }
        return true;
    }

    private void ShowValidation(Control control, string message)
    {
        MessageBox.Show(this, message, "输入无效", MessageBoxButton.OK, MessageBoxImage.Warning);
        control.Focus();
    }

    private void ClearLog(object sender, RoutedEventArgs e)
    {
        LogText.Text = "";
    }

    private void Window_Closing(object? sender, CancelEventArgs e)
    {
        if (!_running) return;
        e.Cancel = true;
        if (MessageBox.Show(this, "任务仍在运行。关闭窗口将取消任务，是否继续？", "取消并关闭",
                MessageBoxButton.YesNo, MessageBoxImage.Question) != MessageBoxResult.Yes)
            return;
        _closeAfterRun = true;
        RequestCancel();
    }
}
