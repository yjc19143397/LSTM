// CUDA CLI 的独立 Win32 图形前端：只组织参数和转发进程输出，不包含训练算法。
#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <commctrl.h>
#include <commdlg.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cwctype>
#include <deque>
#include <limits>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#pragma comment(lib, "comctl32.lib")
#pragma comment(lib, "comdlg32.lib")
#pragma comment(lib, "user32.lib")
#pragma comment(lib, "gdi32.lib")
#pragma comment(linker,                                                  \
                "\"/manifestdependency:type='win32' "                    \
                "name='Microsoft.Windows.Common-Controls' version='6.0.0.0' " \
                "processorArchitecture='*' publicKeyToken='6595b64144ccf1df' language='*'\"")

namespace {

constexpr UINT WM_APP_OUTPUT = WM_APP + 1;
constexpr UINT WM_APP_PROGRESS = WM_APP + 2;
constexpr UINT WM_APP_FINISHED = WM_APP + 3;

constexpr int ID_MODEL = 1001;
constexpr int ID_CORPUS = 1002;
constexpr int ID_STEPS = 1003;
constexpr int ID_MAX_NEW = 1004;
constexpr int ID_TEMPERATURE = 1005;
constexpr int ID_TOP_K = 1006;
constexpr int ID_PROMPT = 1007;
constexpr int ID_DATA = 1008;
constexpr int ID_LOAD = 1009;
constexpr int ID_CHECKPOINT = 1010;
constexpr int ID_DATA_BROWSE = 1011;
constexpr int ID_LOAD_BROWSE = 1012;
constexpr int ID_CHECKPOINT_BROWSE = 1013;
constexpr int ID_START = 1014;
constexpr int ID_CANCEL = 1015;
constexpr int ID_STATUS = 1016;

std::wstring Trim(std::wstring value) {
    size_t first = 0;
    while (first < value.size() && std::iswspace(value[first])) ++first;
    size_t last = value.size();
    while (last > first && std::iswspace(value[last - 1])) --last;
    return value.substr(first, last - first);
}

std::wstring WindowText(HWND control) {
    const int length = GetWindowTextLengthW(control);
    std::vector<wchar_t> buffer((size_t)length + 1, L'\0');
    GetWindowTextW(control, buffer.data(), length + 1);
    return std::wstring(buffer.data());
}

std::wstring ParentDirectory(const std::wstring& path) {
    const size_t slash = path.find_last_of(L"\\/");
    return slash == std::wstring::npos ? std::wstring() : path.substr(0, slash);
}

std::wstring ModuleFileName() {
    std::vector<wchar_t> buffer(1024);
    for (;;) {
        const DWORD length = GetModuleFileNameW(nullptr, buffer.data(), (DWORD)buffer.size());
        if (length == 0) return std::wstring();
        if (length + 1 < buffer.size()) return std::wstring(buffer.data(), length);
        if (buffer.size() >= 32768) return std::wstring();
        buffer.resize(buffer.size() * 2);
    }
}

// 按 CommandLineToArgvW / MSVC 运行库的规则引用单个参数，保留中文和嵌入引号。
std::wstring QuoteArgument(const std::wstring& argument) {
    if (argument.empty()) return L"\"\"";
    bool needs_quotes = false;
    for (wchar_t ch : argument) {
        if (ch == L'"' || std::iswspace(ch)) {
            needs_quotes = true;
            break;
        }
    }
    if (!needs_quotes) return argument;

    std::wstring result = L"\"";
    size_t backslashes = 0;
    for (wchar_t ch : argument) {
        if (ch == L'\\') {
            ++backslashes;
        } else if (ch == L'"') {
            result.append(backslashes * 2 + 1, L'\\');
            result += L'"';
            backslashes = 0;
        } else {
            result.append(backslashes, L'\\');
            result += ch;
            backslashes = 0;
        }
    }
    result.append(backslashes * 2, L'\\');
    result += L'"';
    return result;
}

std::wstring Utf8ToWide(const std::string& text) {
    if (text.empty()) return std::wstring();
    DWORD flags = MB_ERR_INVALID_CHARS;
    int length = MultiByteToWideChar(CP_UTF8, flags, text.data(), (int)text.size(), nullptr, 0);
    if (length == 0) {
        // 即使外部程序产生了个别非法字节，也不能丢失整行日志。
        flags = 0;
        length = MultiByteToWideChar(CP_UTF8, flags, text.data(), (int)text.size(), nullptr, 0);
    }
    if (length == 0) return L"[无法解码的 UTF-8 输出]";
    std::wstring result((size_t)length, L'\0');
    MultiByteToWideChar(CP_UTF8, flags, text.data(), (int)text.size(), result.data(), length);
    return result;
}

bool ParseProgress(const std::string& line, int& percent) {
    const size_t mark = line.find('%');
    if (mark == std::string::npos) return false;
    size_t end = mark;
    while (end > 0 && (line[end - 1] == ' ' || line[end - 1] == '\t')) --end;
    size_t begin = end;
    bool has_digit = false;
    while (begin > 0) {
        const char ch = line[begin - 1];
        if (ch >= '0' && ch <= '9') {
            has_digit = true;
            --begin;
        } else if (ch == '.') {
            --begin;
        } else {
            break;
        }
    }
    if (!has_digit) return false;

    const std::string number = line.substr(begin, end - begin);
    char* parse_end = nullptr;
    errno = 0;
    const double value = std::strtod(number.c_str(), &parse_end);
    if (errno == ERANGE || parse_end != number.c_str() + number.size() || !std::isfinite(value))
        return false;
    percent = (int)std::lround(std::max(0.0, std::min(100.0, value)));
    return true;
}

class GuiApp {
public:
    bool Initialize(HINSTANCE instance, int show_command) {
        instance_ = instance;
        const std::wstring module_path = ModuleFileName();
        if (module_path.empty()) {
            MessageBoxW(nullptr, L"无法确定 GUI 所在目录。", L"启动失败", MB_OK | MB_ICONERROR);
            return false;
        }
        build_directory_ = ParentDirectory(module_path);
        project_root_ = ParentDirectory(ParentDirectory(build_directory_));
        executable_ = build_directory_ + L"\\llm_cuda.exe";
        if (project_root_.empty()) {
            MessageBoxW(nullptr, L"无法确定项目根目录。", L"启动失败", MB_OK | MB_ICONERROR);
            return false;
        }

        INITCOMMONCONTROLSEX controls{};
        controls.dwSize = sizeof(controls);
        controls.dwICC = ICC_PROGRESS_CLASS | ICC_STANDARD_CLASSES;
        InitCommonControlsEx(&controls);

        font_ = CreateFontW(-16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                            OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                            DEFAULT_PITCH | FF_DONTCARE, L"Microsoft YaHei UI");

        WNDCLASSEXW window_class{};
        window_class.cbSize = sizeof(window_class);
        window_class.style = CS_HREDRAW | CS_VREDRAW;
        window_class.lpfnWndProc = &GuiApp::WindowProc;
        window_class.hInstance = instance_;
        window_class.hIcon = LoadIconW(nullptr, IDI_APPLICATION);
        window_class.hCursor = LoadCursorW(nullptr, IDC_ARROW);
        window_class.hbrBackground = (HBRUSH)(COLOR_BTNFACE + 1);
        window_class.lpszClassName = L"LlmCudaNativeGui";
        window_class.hIconSm = window_class.hIcon;
        if (!RegisterClassExW(&window_class)) {
            MessageBoxW(nullptr, L"注册窗口类失败。", L"启动失败", MB_OK | MB_ICONERROR);
            return false;
        }

        RECT rectangle{0, 0, 900, 656};
        const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
        AdjustWindowRectEx(&rectangle, style, FALSE, 0);
        hwnd_ = CreateWindowExW(0, window_class.lpszClassName, L"CUDA 语言模型图形界面", style,
                                CW_USEDEFAULT, CW_USEDEFAULT, rectangle.right - rectangle.left,
                                rectangle.bottom - rectangle.top, nullptr, nullptr, instance_, this);
        if (hwnd_ == nullptr) {
            MessageBoxW(nullptr, L"创建主窗口失败。", L"启动失败", MB_OK | MB_ICONERROR);
            return false;
        }
        ShowWindow(hwnd_, show_command);
        UpdateWindow(hwnd_);
        return true;
    }

    int MessageLoop() {
        MSG message{};
        while (GetMessageW(&message, nullptr, 0, 0) > 0) {
            TranslateMessage(&message);
            DispatchMessageW(&message);
        }
        return (int)message.wParam;
    }

    ~GuiApp() {
        // 正常路径已在 WM_CLOSE 等待；这里作为异常退出路径的最后保障。
        if (worker_.joinable()) {
            closing_.store(true);
            cancel_requested_.store(true);
            TerminateChild();
            worker_.join();
        }
        if (font_ != nullptr) DeleteObject(font_);
    }

private:
    HWND MakeControl(DWORD extended_style, const wchar_t* class_name, const wchar_t* text,
                     DWORD style, int x, int y, int width, int height, int id = 0) {
        HWND control = CreateWindowExW(extended_style, class_name, text,
                                       WS_CHILD | WS_VISIBLE | style, x, y, width, height, hwnd_,
                                       (HMENU)(INT_PTR)id, instance_, nullptr);
        if (control != nullptr && font_ != nullptr)
            SendMessageW(control, WM_SETFONT, (WPARAM)font_, TRUE);
        return control;
    }

    void MakeLabel(const wchar_t* text, int x, int y, int width = 80) {
        MakeControl(0, L"STATIC", text, SS_LEFT, x, y + 4, width, 20);
    }

    void CreateControls() {
        MakeLabel(L"模型", 16, 14);
        model_ = MakeControl(0, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 100, 14, 200,
                             240, ID_MODEL);
        SendMessageW(model_, CB_ADDSTRING, 0, (LPARAM)L"char-lstm（字符 LSTM）");
        SendMessageW(model_, CB_ADDSTRING, 0, (LPARAM)L"transformer（BPE + GPT）");
        SendMessageW(model_, CB_SETCURSEL, 0, 0);

        MakeLabel(L"语料", 330, 14);
        corpus_ = MakeControl(0, L"COMBOBOX", L"", CBS_DROPDOWNLIST | WS_TABSTOP, 414, 14, 270,
                              200, ID_CORPUS);

        MakeLabel(L"训练步数", 16, 50);
        steps_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"2000",
                             ES_AUTOHSCROLL | WS_TABSTOP, 100, 50, 90, 24, ID_STEPS);
        MakeLabel(L"生成 token 数", 214, 50, 110);
        max_new_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"100",
                               ES_AUTOHSCROLL | WS_TABSTOP, 330, 50, 90, 24, ID_MAX_NEW);
        MakeLabel(L"温度", 448, 50);
        temperature_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"0.9",
                                   ES_AUTOHSCROLL | WS_TABSTOP, 532, 50, 90, 24, ID_TEMPERATURE);
        MakeLabel(L"top-k", 650, 50);
        top_k_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"40",
                             ES_AUTOHSCROLL | WS_TABSTOP, 734, 50, 90, 24, ID_TOP_K);

        MakeLabel(L"Prompt", 16, 86);
        prompt_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"",
                              ES_AUTOHSCROLL | WS_TABSTOP, 100, 86, 784, 24, ID_PROMPT);

        MakeLabel(L"自定义语料", 16, 122);
        data_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, 100, 122,
                            680, 24, ID_DATA);
        data_browse_ = MakeControl(0, L"BUTTON", L"浏览...", BS_PUSHBUTTON | WS_TABSTOP, 794, 121,
                                   90, 26, ID_DATA_BROWSE);
        SendMessageW(data_, EM_SETCUEBANNER, TRUE,
                     (LPARAM)L"可选 UTF-8 文件；填写后优先于上方语料");

        MakeLabel(L"加载权重", 16, 158);
        load_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"", ES_AUTOHSCROLL | WS_TABSTOP, 100, 158,
                            680, 24, ID_LOAD);
        load_browse_ = MakeControl(0, L"BUTTON", L"浏览...", BS_PUSHBUTTON | WS_TABSTOP, 794, 157,
                                   90, 26, ID_LOAD_BROWSE);
        SendMessageW(load_, EM_SETCUEBANNER, TRUE, (LPARAM)L"可选；配合训练步数 0 可只生成");

        MakeLabel(L"保存权重", 16, 194);
        checkpoint_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"",
                                  ES_AUTOHSCROLL | WS_TABSTOP, 100, 194, 680, 24, ID_CHECKPOINT);
        checkpoint_browse_ = MakeControl(0, L"BUTTON", L"浏览...", BS_PUSHBUTTON | WS_TABSTOP, 794,
                                         193, 90, 26, ID_CHECKPOINT_BROWSE);

        start_ = MakeControl(0, L"BUTTON", L"开始", BS_DEFPUSHBUTTON | WS_TABSTOP, 100, 234, 110,
                             28, ID_START);
        cancel_ = MakeControl(0, L"BUTTON", L"取消", BS_PUSHBUTTON | WS_TABSTOP, 224, 234, 110,
                              28, ID_CANCEL);
        status_ = MakeControl(0, L"STATIC", L"", SS_LEFT, 356, 239, 528, 20, ID_STATUS);

        progress_ = MakeControl(0, PROGRESS_CLASSW, L"", PBS_SMOOTH, 16, 276, 868, 20);
        SendMessageW(progress_, PBM_SETRANGE, 0, MAKELPARAM(0, 100));
        SendMessageW(progress_, PBM_SETPOS, 0, 0);
        MakeControl(0, L"STATIC", L"运行日志", SS_LEFT, 16, 308, 120, 20);
        log_ = MakeControl(WS_EX_CLIENTEDGE, L"EDIT", L"",
                           ES_MULTILINE | ES_READONLY | ES_AUTOVSCROLL | WS_VSCROLL | WS_TABSTOP,
                           16, 332, 868, 306);
        SendMessageW(log_, EM_SETLIMITTEXT, 8 * 1024 * 1024, 0);

        UpdateModelDefaults(true);
        SetInputsEnabled(true);
        EnableWindow(cancel_, FALSE);
        SetWindowTextW(status_, L"就绪。训练步数设为 0 可只生成（通常需要加载已有权重）。");
        AppendLog(L"请选择参数后点击“开始”。GUI 调用 cuda\\build\\llm_cuda.exe，不执行交互模式。\r\n");
    }

    int SelectedModel() const {
        const LRESULT selection = SendMessageW(model_, CB_GETCURSEL, 0, 0);
        return selection == 1 ? 1 : 0;
    }

    std::wstring DefaultCheckpoint(int model) const {
        return std::wstring(L"artifacts\\checkpoints\\") +
               (model == 0 ? L"char_lstm.cclm" : L"transformer.cclm");
    }

    void UpdateModelDefaults(bool initial) {
        const int model = SelectedModel();
        const LRESULT corpus_selection = initial ? 0 : SendMessageW(corpus_, CB_GETCURSEL, 0, 0);
        SendMessageW(corpus_, CB_RESETCONTENT, 0, 0);
        const wchar_t* default_corpus = model == 0 ? L"默认语料（内置古诗词）"
                                                   : L"默认语料（TinyShakespeare）";
        SendMessageW(corpus_, CB_ADDSTRING, 0, (LPARAM)default_corpus);
        SendMessageW(corpus_, CB_ADDSTRING, 0, (LPARAM)L"NLTK 英文词表");
        SendMessageW(corpus_, CB_SETCURSEL, corpus_selection == 1 ? 1 : 0, 0);

        const std::wstring checkpoint = Trim(WindowText(checkpoint_));
        if (initial || checkpoint.empty() || _wcsicmp(checkpoint.c_str(), DefaultCheckpoint(0).c_str()) == 0 ||
            _wcsicmp(checkpoint.c_str(), DefaultCheckpoint(1).c_str()) == 0)
            SetWindowTextW(checkpoint_, DefaultCheckpoint(model).c_str());

        const std::wstring prompt = WindowText(prompt_);
        if (initial || prompt.empty() || prompt == L"床前明月光" || prompt == L"ROMEO:")
            SetWindowTextW(prompt_, model == 0 ? L"床前明月光" : L"ROMEO:");

        const std::wstring max_new = Trim(WindowText(max_new_));
        if (initial || max_new.empty() || max_new == L"100" || max_new == L"120")
            SetWindowTextW(max_new_, model == 0 ? L"100" : L"120");
    }

    void SetInputsEnabled(bool enabled) {
        const HWND controls[] = {model_,   corpus_,   steps_,       max_new_,
                                 temperature_, top_k_, prompt_,      data_,
                                 load_,    checkpoint_, data_browse_, load_browse_,
                                 checkpoint_browse_};
        for (HWND control : controls) EnableWindow(control, enabled);
        EnableWindow(start_, enabled);
    }

    void AppendLog(const std::wstring& text) {
        const int length = GetWindowTextLengthW(log_);
        SendMessageW(log_, EM_SETSEL, length, length);
        SendMessageW(log_, EM_REPLACESEL, FALSE, (LPARAM)text.c_str());
    }

    void DrainLogQueue() {
        std::deque<std::wstring> messages;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            messages.swap(log_queue_);
        }
        for (const std::wstring& message : messages) AppendLog(message);
    }

    void QueueLog(std::wstring text) {
        if (closing_.load()) return;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            log_queue_.push_back(std::move(text));
        }
        if (!closing_.load()) PostMessageW(hwnd_, WM_APP_OUTPUT, 0, 0);
    }

    void HandleOutputLine(const std::string& line) {
        int percent = 0;
        const bool is_progress = line.find('[') != std::string::npos &&
                                 line.find(']') != std::string::npos &&
                                 line.find(" ETA ") != std::string::npos;
        if (is_progress && ParseProgress(line, percent)) {
            // \r 刷新的每一帧只更新进度条，不灌入日志控件。
            if (!closing_.load()) PostMessageW(hwnd_, WM_APP_PROGRESS, (WPARAM)percent, 0);
            return;
        }
        QueueLog(Utf8ToWide(line) + L"\r\n");
    }

    bool BuildChildEnvironment(std::vector<wchar_t>& block) {
        block.clear();
        LPWCH environment = GetEnvironmentStringsW();
        if (environment == nullptr) return false;
        for (const wchar_t* entry = environment; *entry != L'\0'; entry += wcslen(entry) + 1) {
            if (_wcsnicmp(entry, L"LLM_PROGRESS=", 13) != 0)
                block.insert(block.end(), entry, entry + wcslen(entry) + 1);
        }
        FreeEnvironmentStringsW(environment);
        const wchar_t* progress = L"LLM_PROGRESS=1";
        block.insert(block.end(), progress, progress + wcslen(progress) + 1);
        block.push_back(L'\0');
        return true;
    }

    bool ReadInteger(HWND control, const wchar_t* name, int& value) {
        const std::wstring text = Trim(WindowText(control));
        wchar_t* end = nullptr;
        errno = 0;
        const long long parsed = wcstoll(text.c_str(), &end, 10);
        if (text.empty() || errno == ERANGE || end != text.c_str() + text.size() || parsed < 0 ||
            parsed > std::numeric_limits<int>::max()) {
            MessageBoxW(hwnd_, (std::wstring(name) + L"必须是 0 到 2147483647 之间的整数。").c_str(),
                        L"输入无效", MB_OK | MB_ICONWARNING);
            SetFocus(control);
            return false;
        }
        value = (int)parsed;
        return true;
    }

    bool ReadTemperature(double& value) {
        const std::wstring text = Trim(WindowText(temperature_));
        wchar_t* end = nullptr;
        errno = 0;
        value = wcstod(text.c_str(), &end);
        if (text.empty() || errno == ERANGE || end != text.c_str() + text.size() ||
            !std::isfinite(value) || value <= 0.0 ||
            value > std::numeric_limits<float>::max()) {
            MessageBoxW(hwnd_, L"temperature 必须是大于 0 的有限浮点数。", L"输入无效",
                        MB_OK | MB_ICONWARNING);
            SetFocus(temperature_);
            return false;
        }
        return true;
    }

    bool FileExists(const std::wstring& path) const {
        const DWORD attributes = GetFileAttributesW(path.c_str());
        return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) == 0;
    }

    void BrowseFile(HWND target, bool save, bool data_file) {
        std::vector<wchar_t> file(32768, L'\0');
        const std::wstring initial = WindowText(target);
        if (!initial.empty() && initial.size() + 1 < file.size())
            std::copy(initial.begin(), initial.end(), file.begin());
        const wchar_t* filter = data_file
                                    ? L"文本文件 (*.txt)\0*.txt\0所有文件 (*.*)\0*.*\0\0"
                                    : L"权重文件 (*.cclm)\0*.cclm\0所有文件 (*.*)\0*.*\0\0";
        OPENFILENAMEW dialog{};
        dialog.lStructSize = sizeof(dialog);
        dialog.hwndOwner = hwnd_;
        dialog.lpstrFilter = filter;
        dialog.lpstrFile = file.data();
        dialog.nMaxFile = (DWORD)file.size();
        dialog.lpstrInitialDir = project_root_.c_str();
        dialog.lpstrDefExt = data_file ? L"txt" : L"cclm";
        dialog.lpstrTitle = save ? L"选择权重保存路径" : L"选择文件";
        dialog.Flags = OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST |
                       (save ? OFN_OVERWRITEPROMPT : OFN_FILEMUSTEXIST);
        const BOOL selected = save ? GetSaveFileNameW(&dialog) : GetOpenFileNameW(&dialog);
        if (selected) SetWindowTextW(target, file.data());
    }

    bool TerminateChild() {
        HANDLE process = nullptr;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            process = process_handle_;
        }
        if (process == nullptr) return true;
        return TerminateProcess(process, 1) != FALSE;
    }

    void CancelRun() {
        if (!running_) return;
        cancel_requested_.store(true);
        SetWindowTextW(status_, L"正在取消并等待子进程退出...");
        EnableWindow(cancel_, FALSE);
        if (!TerminateChild()) {
            const DWORD error = GetLastError();
            AppendLog(L"终止子进程失败，Windows 错误码：" + std::to_wstring(error) + L"\r\n");
            EnableWindow(cancel_, TRUE);
        }
    }

    void StartRun() {
        if (running_) return;
        if (!FileExists(executable_)) {
            MessageBoxW(hwnd_, (L"找不到 CLI 可执行文件：\r\n" + executable_ +
                                L"\r\n请先成功运行 cuda\\build.bat。").c_str(),
                        L"无法启动", MB_OK | MB_ICONERROR);
            return;
        }
        int steps = 0;
        int max_new = 0;
        int top_k = 0;
        double temperature = 0.0;
        if (!ReadInteger(steps_, L"训练步数", steps) ||
            !ReadInteger(max_new_, L"生成 token 数", max_new) ||
            !ReadTemperature(temperature) || !ReadInteger(top_k_, L"top-k", top_k))
            return;

        const int model = SelectedModel();
        const std::wstring model_name = model == 0 ? L"char-lstm" : L"transformer";
        std::vector<std::wstring> arguments = {
            model_name, L"--steps", std::to_wstring(steps), L"--max-new-tokens",
            std::to_wstring(max_new), L"--temperature", Trim(WindowText(temperature_)),
            L"--top-k", std::to_wstring(top_k)};
        const std::wstring corpus =
            SendMessageW(corpus_, CB_GETCURSEL, 0, 0) == 1
                ? L"nltk-words"
                : (model == 0 ? L"poetry" : L"shakespeare");
        arguments.push_back(L"--corpus");
        arguments.push_back(corpus);
        const auto add_optional = [&](const wchar_t* option, HWND control) {
            const std::wstring value = Trim(WindowText(control));
            if (!value.empty()) {
                arguments.push_back(option);
                arguments.push_back(value);
            }
        };
        add_optional(L"--prompt", prompt_);
        add_optional(L"--data", data_);
        add_optional(L"--load", load_);
        add_optional(L"--checkpoint", checkpoint_);

        std::wstring command = QuoteArgument(executable_);
        for (const std::wstring& argument : arguments)
            command += L" " + QuoteArgument(argument);

        SECURITY_ATTRIBUTES security{};
        security.nLength = sizeof(security);
        security.bInheritHandle = TRUE;
        HANDLE read_pipe = nullptr;
        HANDLE write_pipe = nullptr;
        if (!CreatePipe(&read_pipe, &write_pipe, &security, 0) ||
            !SetHandleInformation(read_pipe, HANDLE_FLAG_INHERIT, 0)) {
            if (read_pipe != nullptr) CloseHandle(read_pipe);
            if (write_pipe != nullptr) CloseHandle(write_pipe);
            MessageBoxW(hwnd_, L"创建输出管道失败。", L"无法启动", MB_OK | MB_ICONERROR);
            return;
        }
        HANDLE null_input = CreateFileW(L"NUL", GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                                        &security, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (null_input == INVALID_HANDLE_VALUE) {
            CloseHandle(read_pipe);
            CloseHandle(write_pipe);
            MessageBoxW(hwnd_, L"打开空输入设备失败。", L"无法启动", MB_OK | MB_ICONERROR);
            return;
        }
        std::vector<wchar_t> environment;
        if (!BuildChildEnvironment(environment)) {
            CloseHandle(read_pipe);
            CloseHandle(write_pipe);
            CloseHandle(null_input);
            MessageBoxW(hwnd_, L"创建子进程环境失败。", L"无法启动", MB_OK | MB_ICONERROR);
            return;
        }

        STARTUPINFOW startup{};
        startup.cb = sizeof(startup);
        startup.dwFlags = STARTF_USESTDHANDLES | STARTF_USESHOWWINDOW;
        startup.wShowWindow = SW_HIDE;
        startup.hStdInput = null_input;
        startup.hStdOutput = write_pipe;
        startup.hStdError = write_pipe;
        PROCESS_INFORMATION process{};
        std::vector<wchar_t> mutable_command(command.begin(), command.end());
        mutable_command.push_back(L'\0');
        const BOOL created = CreateProcessW(
            executable_.c_str(), mutable_command.data(), nullptr, nullptr, TRUE,
            CREATE_NO_WINDOW | CREATE_UNICODE_ENVIRONMENT, environment.data(), project_root_.c_str(),
            &startup, &process);
        const DWORD create_error = created ? ERROR_SUCCESS : GetLastError();
        CloseHandle(write_pipe);
        CloseHandle(null_input);
        if (!created) {
            CloseHandle(read_pipe);
            MessageBoxW(hwnd_, (L"CreateProcessW 失败，Windows 错误码：" +
                                std::to_wstring(create_error)).c_str(),
                        L"无法启动", MB_OK | MB_ICONERROR);
            return;
        }

        cancel_requested_.store(false);
        current_steps_ = steps;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            process_handle_ = process.hProcess;
        }
        try {
            worker_ = std::thread(&GuiApp::WorkerMain, this, read_pipe, process.hProcess,
                                  process.hThread);
        } catch (...) {
            TerminateProcess(process.hProcess, 1);
            WaitForSingleObject(process.hProcess, INFINITE);
            CloseHandle(read_pipe);
            CloseHandle(process.hProcess);
            CloseHandle(process.hThread);
            {
                std::lock_guard<std::mutex> lock(mutex_);
                process_handle_ = nullptr;
            }
            MessageBoxW(hwnd_, L"创建后台读取线程失败，子进程已终止。", L"无法启动",
                        MB_OK | MB_ICONERROR);
            return;
        }

        running_ = true;
        SetWindowTextW(log_, L"");
        SendMessageW(progress_, PBM_SETPOS, 0, 0);
        AppendLog(L"运行命令：\r\n" + command + L"\r\n\r\n");
        SetWindowTextW(status_, L"正在运行；stdout / stderr 已合并读取。");
        SetInputsEnabled(false);
        EnableWindow(cancel_, TRUE);
    }

    void WorkerMain(HANDLE read_pipe, HANDLE process, HANDLE thread_handle) {
        char buffer[4096];
        std::string line;
        bool previous_cr = false;
        for (;;) {
            DWORD bytes_read = 0;
            const BOOL read_ok = ReadFile(read_pipe, buffer, sizeof(buffer), &bytes_read, nullptr);
            if (!read_ok || bytes_read == 0) {
                if (!read_ok) {
                    const DWORD error = GetLastError();
                    if (error != ERROR_BROKEN_PIPE && !closing_.load()) {
                        QueueLog(L"读取子进程输出失败，Windows 错误码：" + std::to_wstring(error) +
                                 L"\r\n");
                        TerminateProcess(process, 1);
                    }
                }
                break;
            }
            // 先按 ASCII 分隔符组行，再对完整行做 UTF-8 转换；多字节字符跨 read 不会截断。
            for (DWORD index = 0; index < bytes_read; ++index) {
                const char ch = buffer[index];
                if (ch == '\r' || ch == '\n') {
                    if (ch == '\n' && previous_cr) {
                        previous_cr = false;
                        continue;
                    }
                    HandleOutputLine(line);
                    line.clear();
                    previous_cr = ch == '\r';
                } else {
                    previous_cr = false;
                    line.push_back(ch);
                }
            }
        }
        if (!line.empty()) HandleOutputLine(line);
        CloseHandle(read_pipe);

        WaitForSingleObject(process, INFINITE);
        DWORD exit_code = 1;
        if (!GetExitCodeProcess(process, &exit_code)) exit_code = 1;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            process_handle_ = nullptr;
            exit_code_ = exit_code;
        }
        CloseHandle(process);
        CloseHandle(thread_handle);
        if (!closing_.load()) PostMessageW(hwnd_, WM_APP_FINISHED, 0, 0);
    }

    void FinishRun() {
        DrainLogQueue();
        if (worker_.joinable()) worker_.join();
        running_ = false;
        DWORD exit_code = 1;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            exit_code = exit_code_;
        }
        const bool cancelled = cancel_requested_.load();
        wchar_t message[192];
        if (cancelled) {
            swprintf_s(message, _countof(message),
                       L"已取消，子进程退出码：%lu（0x%08lX）。\r\n",
                       (unsigned long)exit_code, (unsigned long)exit_code);
            SetWindowTextW(status_, L"已取消，子进程和后台线程均已结束。");
        } else {
            swprintf_s(message, _countof(message),
                       L"子进程已结束，退出码：%lu（0x%08lX）。\r\n",
                       (unsigned long)exit_code, (unsigned long)exit_code);
            SetWindowTextW(status_, exit_code == 0 ? L"运行完成。" : L"运行失败，请查看日志。 ");
        }
        AppendLog(message);
        if (exit_code == 0 && !cancelled) SendMessageW(progress_, PBM_SETPOS, 100, 0);
        SetInputsEnabled(true);
        EnableWindow(cancel_, FALSE);
    }

    void CloseWindow() {
        closing_.store(true);
        cancel_requested_.store(true);
        if (running_ || worker_.joinable()) {
            SetWindowTextW(status_, L"正在终止子进程并等待清理...");
            EnableWindow(cancel_, FALSE);
            TerminateChild();
            // 此时窗口仍有效；join 返回后不会再有后台线程访问或投递到该窗口。
            if (worker_.joinable()) worker_.join();
            running_ = false;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            log_queue_.clear();
        }
        DestroyWindow(hwnd_);
    }

    static LRESULT CALLBACK WindowProc(HWND hwnd, UINT message, WPARAM w_param, LPARAM l_param) {
        GuiApp* self = (GuiApp*)GetWindowLongPtrW(hwnd, GWLP_USERDATA);
        if (message == WM_NCCREATE) {
            self = (GuiApp*)((CREATESTRUCTW*)l_param)->lpCreateParams;
            self->hwnd_ = hwnd;
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, (LONG_PTR)self);
        }
        if (self == nullptr) return DefWindowProcW(hwnd, message, w_param, l_param);

        switch (message) {
            case WM_CREATE:
                self->CreateControls();
                return 0;
            case WM_COMMAND:
                switch (LOWORD(w_param)) {
                    case ID_MODEL:
                        if (HIWORD(w_param) == CBN_SELCHANGE) self->UpdateModelDefaults(false);
                        return 0;
                    case ID_START:
                        self->StartRun();
                        return 0;
                    case ID_CANCEL:
                        self->CancelRun();
                        return 0;
                    case ID_DATA_BROWSE:
                        self->BrowseFile(self->data_, false, true);
                        return 0;
                    case ID_LOAD_BROWSE:
                        self->BrowseFile(self->load_, false, false);
                        return 0;
                    case ID_CHECKPOINT_BROWSE:
                        self->BrowseFile(self->checkpoint_, true, false);
                        return 0;
                    default:
                        break;
                }
                break;
            case WM_APP_OUTPUT:
                self->DrainLogQueue();
                return 0;
            case WM_APP_PROGRESS:
                SendMessageW(self->progress_, PBM_SETPOS, w_param, 0);
                return 0;
            case WM_APP_FINISHED:
                self->FinishRun();
                return 0;
            case WM_CLOSE:
                self->CloseWindow();
                return 0;
            case WM_DESTROY:
                PostQuitMessage(0);
                return 0;
            default:
                break;
        }
        return DefWindowProcW(hwnd, message, w_param, l_param);
    }

    HINSTANCE instance_ = nullptr;
    HWND hwnd_ = nullptr;
    HFONT font_ = nullptr;
    HWND model_ = nullptr;
    HWND corpus_ = nullptr;
    HWND steps_ = nullptr;
    HWND max_new_ = nullptr;
    HWND temperature_ = nullptr;
    HWND top_k_ = nullptr;
    HWND prompt_ = nullptr;
    HWND data_ = nullptr;
    HWND load_ = nullptr;
    HWND checkpoint_ = nullptr;
    HWND data_browse_ = nullptr;
    HWND load_browse_ = nullptr;
    HWND checkpoint_browse_ = nullptr;
    HWND start_ = nullptr;
    HWND cancel_ = nullptr;
    HWND status_ = nullptr;
    HWND progress_ = nullptr;
    HWND log_ = nullptr;

    std::wstring build_directory_;
    std::wstring project_root_;
    std::wstring executable_;
    std::thread worker_;
    std::mutex mutex_;
    HANDLE process_handle_ = nullptr;
    std::deque<std::wstring> log_queue_;
    DWORD exit_code_ = 1;
    std::atomic<bool> cancel_requested_{false};
    std::atomic<bool> closing_{false};
    bool running_ = false;
    int current_steps_ = 0;
};

}  // namespace

int WINAPI wWinMain(HINSTANCE instance, HINSTANCE, LPWSTR, int show_command) {
    GuiApp app;
    if (!app.Initialize(instance, show_command)) return 1;
    return app.MessageLoop();
}
