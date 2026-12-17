namespace LlmLab.Gui;

internal sealed class AdvancedOptions
{
    public string PythonPath { get; set; } = "python";
    public string Device { get; set; } = "auto";
    public double Temperature { get; set; } = 0.9;
    public int TopK { get; set; } = 40;
    public string CustomDataPath { get; set; } = "";
    public string AdditionalPrompts { get; set; } = "";
    public bool Interactive { get; set; }
    public bool Scratch { get; set; }
    public bool IntelNpu { get; set; }
    public int VocabularySize { get; set; } = 16384;
    public int BlockSize { get; set; } = 256;
    public int BatchSize { get; set; } = 24;
    public int LayerCount { get; set; } = 12;
    public int HeadCount { get; set; } = 12;
    public int EmbeddingSize { get; set; } = 576;
    public int BpeCharacters { get; set; }
    public string BpeExtra { get; set; } = "none";
    public bool RetrainBpe { get; set; }

    public AdvancedOptions Clone() => (AdvancedOptions)MemberwiseClone();

    public void ApplyQuickPreset()
    {
        LayerCount = 4;
        HeadCount = 4;
        EmbeddingSize = 192;
        BlockSize = 128;
        BatchSize = 16;
    }

    public void Reset()
    {
        PythonPath = "python";
        Device = "auto";
        Temperature = 0.9;
        TopK = 40;
        CustomDataPath = "";
        AdditionalPrompts = "";
        Interactive = false;
        Scratch = false;
        IntelNpu = false;
        VocabularySize = 16384;
        BlockSize = 256;
        BatchSize = 24;
        LayerCount = 12;
        HeadCount = 12;
        EmbeddingSize = 576;
        BpeCharacters = 0;
        BpeExtra = "none";
        RetrainBpe = false;
    }
}
