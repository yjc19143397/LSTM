using System.Globalization;
using System.IO;
using System.Windows;
using System.Windows.Controls;
using Microsoft.Win32;

namespace LlmLab.Gui;

internal partial class AdvancedOptionsWindow : Window
{
    private readonly string _projectRoot;
    private readonly bool _isPython;
    private readonly bool _isTransformer;
    private readonly AdvancedOptions _options;
    private AdvancedOptions _confirmedOptions;

    public AdvancedOptions Options => _confirmedOptions;

    public AdvancedOptionsWindow(
        string projectRoot,
        bool isPython,
        bool isTransformer,
        AdvancedOptions options)
    {
        InitializeComponent();
        _projectRoot = projectRoot;
        _isPython = isPython;
        _isTransformer = isTransformer;
        _options = options.Clone();
        _confirmedOptions = _options.Clone();

        ContextText.Text = (_isPython ? "Python / PyTorch" : "CUDA / C++") +
                           "  ·  " + (_isTransformer ? "Transformer" : "char-lstm");
        PythonCard.Visibility = _isPython ? Visibility.Visible : Visibility.Collapsed;
        ScratchCheck.Visibility = _isPython && !_isTransformer
            ? Visibility.Visible
            : Visibility.Collapsed;
        CustomDataCard.Visibility = CustomDataAvailable ? Visibility.Visible : Visibility.Collapsed;
        TransformerCard.Visibility = _isTransformer ? Visibility.Visible : Visibility.Collapsed;
        LoadControls();
    }

    private bool CustomDataAvailable => !_isPython || _isTransformer;

    private void LoadControls()
    {
        PythonPathText.Text = _options.PythonPath;
        SelectComboValue(DeviceCombo, _options.Device);
        TemperatureText.Text = _options.Temperature.ToString(CultureInfo.CurrentCulture);
        TopKText.Text = _options.TopK.ToString(CultureInfo.CurrentCulture);
        CustomDataPathText.Text = _options.CustomDataPath;
        AdditionalPromptsText.Text = _options.AdditionalPrompts;
        InteractiveCheck.IsChecked = _options.Interactive;
        ScratchCheck.IsChecked = _options.Scratch;
        IntelNpuCheck.IsChecked = _options.IntelNpu;
        VocabularySizeText.Text = _options.VocabularySize.ToString(CultureInfo.CurrentCulture);
        BlockSizeText.Text = _options.BlockSize.ToString(CultureInfo.CurrentCulture);
        BatchSizeText.Text = _options.BatchSize.ToString(CultureInfo.CurrentCulture);
        LayerCountText.Text = _options.LayerCount.ToString(CultureInfo.CurrentCulture);
        HeadCountText.Text = _options.HeadCount.ToString(CultureInfo.CurrentCulture);
        EmbeddingSizeText.Text = _options.EmbeddingSize.ToString(CultureInfo.CurrentCulture);
        BpeCharactersText.Text = _options.BpeCharacters.ToString(CultureInfo.CurrentCulture);
        SelectComboValue(BpeExtraCombo, _options.BpeExtra);
        RetrainBpeCheck.IsChecked = _options.RetrainBpe;
    }

    private static void SelectComboValue(ComboBox comboBox, string value)
    {
        foreach (object item in comboBox.Items)
        {
            if (item is ComboBoxItem comboItem &&
                string.Equals(comboItem.Content as string, value, StringComparison.Ordinal))
            {
                comboBox.SelectedItem = comboItem;
                return;
            }
        }
        comboBox.SelectedIndex = 0;
    }

    private static string SelectedComboValue(ComboBox comboBox)
    {
        return (comboBox.SelectedItem as ComboBoxItem)?.Content as string ?? "";
    }

    private void BrowseCustomData_Click(object sender, RoutedEventArgs e)
    {
        var dialog = new OpenFileDialog
        {
            Title = "选择 UTF-8 语料文件",
            Filter = "文本文件 (*.txt)|*.txt|所有文件 (*.*)|*.*",
            InitialDirectory = Path.Combine(_projectRoot, "data"),
            FileName = CustomDataPathText.Text,
        };
        if (dialog.ShowDialog(this) == true) CustomDataPathText.Text = dialog.FileName;
    }

    private void RestoreDefaults_Click(object sender, RoutedEventArgs e)
    {
        _options.Reset();
        LoadControls();
    }

    private void Cancel_Click(object sender, RoutedEventArgs e)
    {
        DialogResult = false;
    }

    private void Confirm_Click(object sender, RoutedEventArgs e)
    {
        if (!TryValidateAndSave()) return;
        _confirmedOptions = _options.Clone();
        DialogResult = true;
    }

    private bool TryValidateAndSave()
    {
        string pythonPath = PythonPathText.Text.Trim();
        if (_isPython && pythonPath.Length == 0)
        {
            ShowValidation(PythonPathText, "请填写 Python 解释器路径或命令名。");
            return false;
        }

        if (!TryReadTemperature(out double temperature)) return false;
        if (!TryReadInt(TopKText, "Top-k", _isPython ? 1 : 0, out int topK)) return false;

        string customDataPath = CustomDataPathText.Text.Trim();
        if (CustomDataAvailable && customDataPath.Length > 0 &&
            !File.Exists(ResolveProjectPath(customDataPath)))
        {
            ShowValidation(CustomDataPathText, "自定义语料文件不存在，请选择有效文件或清空路径。");
            return false;
        }

        if (_isTransformer)
        {
            if (!TryReadInt(VocabularySizeText, "词表大小", 1, out int vocabularySize) ||
                !TryReadInt(BlockSizeText, "上下文长度", 1, out int blockSize) ||
                !TryReadInt(BatchSizeText, "批大小", 1, out int batchSize) ||
                !TryReadInt(LayerCountText, "层数", 1, out int layerCount) ||
                !TryReadInt(HeadCountText, "注意力头数", 1, out int headCount) ||
                !TryReadInt(EmbeddingSizeText, "嵌入维度", 1, out int embeddingSize))
                return false;

            if (embeddingSize % headCount != 0)
            {
                ShowValidation(EmbeddingSizeText, "嵌入维度必须能被注意力头数整除。");
                return false;
            }

            if (!TryReadInt(BpeCharactersText, "BPE 字符数", 0, out int bpeCharacters))
                return false;

            _options.VocabularySize = vocabularySize;
            _options.BlockSize = blockSize;
            _options.BatchSize = batchSize;
            _options.LayerCount = layerCount;
            _options.HeadCount = headCount;
            _options.EmbeddingSize = embeddingSize;
            _options.BpeCharacters = bpeCharacters;
            _options.BpeExtra = SelectedComboValue(BpeExtraCombo);
            _options.RetrainBpe = RetrainBpeCheck.IsChecked == true;
        }

        if (_isPython)
        {
            _options.PythonPath = pythonPath;
            _options.Device = SelectedComboValue(DeviceCombo);
            _options.IntelNpu = IntelNpuCheck.IsChecked == true;
            if (!_isTransformer) _options.Scratch = ScratchCheck.IsChecked == true;
        }
        if (CustomDataAvailable) _options.CustomDataPath = customDataPath;

        _options.Temperature = temperature;
        _options.TopK = topK;
        _options.AdditionalPrompts = AdditionalPromptsText.Text;
        _options.Interactive = InteractiveCheck.IsChecked == true;
        return true;
    }

    private string ResolveProjectPath(string path)
    {
        return Path.IsPathRooted(path) ? path : Path.Combine(_projectRoot, path);
    }

    private bool TryReadTemperature(out double temperature)
    {
        string text = TemperatureText.Text.Trim();
        bool parsed = double.TryParse(
                          text, NumberStyles.Float, CultureInfo.CurrentCulture, out temperature) ||
                      double.TryParse(
                          text, NumberStyles.Float, CultureInfo.InvariantCulture, out temperature);
        if (!parsed || !double.IsFinite(temperature) || temperature <= 0.0)
        {
            ShowValidation(TemperatureText, "采样温度必须是大于 0 的有限数值。");
            temperature = 0.0;
            return false;
        }
        return true;
    }

    private bool TryReadInt(TextBox textBox, string name, int minimum, out int value)
    {
        if (!int.TryParse(
                textBox.Text.Trim(), NumberStyles.Integer, CultureInfo.CurrentCulture, out value) ||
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
        control.BringIntoView();
        control.Focus();
        if (control is TextBox textBox) textBox.SelectAll();
    }
}
