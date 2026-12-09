/* Start the bundled pythonw with no console. Forwards dropped files and arguments. */
#define UNICODE
#define _UNICODE
#include <string.h>
#include <windows.h>

#define PATH_CAP 32768
#define CMD_CAP 32768

static void dirname_of(wchar_t *path) {
    wchar_t *slash = wcsrchr(path, L'\\');
    if (!slash) {
        return;
    }
    if (slash == path + 2 && path[1] == L':') {
        slash[1] = L'\0';
        return;
    }
    *slash = L'\0';
}

static int append_w(wchar_t *dest, size_t cap, const wchar_t *src) {
    size_t used = wcslen(dest);
    size_t index = 0;
    if (cap == 0) {
        return 0;
    }
    if (used >= cap) {
        dest[cap - 1] = L'\0';
        return 0;
    }
    while (src[index] && used + 1 < cap) {
        dest[used++] = src[index++];
    }
    dest[used] = L'\0';
    return src[index] == L'\0';
}

static void format_ulong(DWORD value, wchar_t *out, size_t cap) {
    wchar_t rev[32];
    size_t n = 0;
    size_t i = 0;
    if (cap == 0) {
        return;
    }
    do {
        rev[n++] = (wchar_t)(L'0' + (value % 10));
        value /= 10;
    } while (value > 0 && n < 31);
    while (n > 0 && i + 1 < cap) {
        out[i++] = rev[--n];
    }
    out[i] = L'\0';
}

static int is_space_w(wchar_t c) {
    return c == L' ' || c == L'\t';
}

static const wchar_t *args_after_exe(const wchar_t *command) {
    while (is_space_w(*command)) {
        command++;
    }
    if (command[0] == L'"') {
        const wchar_t *end = wcschr(command + 1, L'"');
        if (!end) {
            return L"";
        }
        end++;
        while (is_space_w(*end)) {
            end++;
        }
        return end;
    }
    while (*command && !is_space_w(*command)) {
        command++;
    }
    while (is_space_w(*command)) {
        command++;
    }
    return command;
}

static int join_path(const wchar_t *home, const wchar_t *suffix, wchar_t *out, size_t cap) {
    size_t len = wcslen(home);
    out[0] = L'\0';
    if (!append_w(out, cap, home)) {
        return 0;
    }
    if (len > 0 && home[len - 1] != L'\\') {
        if (!append_w(out, cap, L"\\")) {
            return 0;
        }
    }
    return append_w(out, cap, suffix);
}

static void read_log_tail(const wchar_t *home, wchar_t *tail, size_t cap) {
    static wchar_t path[PATH_CAP];
    char bytes[1801];
    LARGE_INTEGER size;
    LARGE_INTEGER start;
    DWORD to_read;
    DWORD read = 0;
    HANDLE file;
    const char *body;

    tail[0] = L'\0';
    if (!join_path(home, L"readout.log", path, PATH_CAP)) {
        append_w(tail, cap, L"(readout.log path is too long)");
        return;
    }
    file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                       NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        append_w(tail, cap, L"(readout.log could not be read)");
        return;
    }
    if (!GetFileSizeEx(file, &size) || size.QuadPart <= 0) {
        CloseHandle(file);
        append_w(tail, cap, L"(readout.log is empty)");
        return;
    }
    start.QuadPart = size.QuadPart > 1800 ? size.QuadPart - 1800 : 0;
    SetFilePointerEx(file, start, NULL, FILE_BEGIN);
    to_read = (DWORD)(sizeof(bytes) - 1);
    if (cap > 1 && to_read >= (DWORD)cap) {
        to_read = (DWORD)(cap - 1);
    }
    if (!ReadFile(file, bytes, to_read, &read, NULL)) {
        CloseHandle(file);
        append_w(tail, cap, L"(failed to read readout.log)");
        return;
    }
    CloseHandle(file);
    bytes[read] = '\0';
    body = bytes;
    if (start.QuadPart > 0) {
        const char *newline = strchr(body, '\n');
        if (newline && newline[1]) {
            body = newline + 1;
        } else {
            while (*body && (((unsigned char)*body) & 0xC0) == 0x80) {
                body++;
            }
        }
    }
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, body, -1, tail, (int)cap)) {
        if (!MultiByteToWideChar(CP_ACP, 0, body, -1, tail, (int)cap)) {
            append_w(tail, cap, L"(could not decode readout.log)");
        }
    }
    tail[cap - 1] = L'\0';
}

static void show_failure(const wchar_t *home, DWORD code) {
    wchar_t message[4096];
    wchar_t tail[2000];
    wchar_t code_text[32];

    message[0] = L'\0';
    format_ulong(code, code_text, 32);
    append_w(message, 4096, L"ReadOut exited with code ");
    append_w(message, 4096, code_text);
    append_w(message, 4096, L".\n\n");
    read_log_tail(home, tail, 2000);
    append_w(message, 4096, tail);
    MessageBoxW(NULL, message, L"ReadOut", MB_ICONERROR);
}

int WINAPI WinMain(HINSTANCE instance, HINSTANCE prev, LPSTR command, int show) {
    static wchar_t home[PATH_CAP];
    static wchar_t python[PATH_CAP];
    static wchar_t cmdline[CMD_CAP];
    const wchar_t *rest;
    DWORD home_len;
    int ok;
    (void)instance;
    (void)prev;
    (void)command;
    (void)show;

    home_len = GetModuleFileNameW(NULL, home, PATH_CAP);
    if (home_len == 0 || home_len >= PATH_CAP) {
        MessageBoxW(NULL, L"ReadOut could not determine its installation path.", L"ReadOut", MB_ICONERROR);
        return 1;
    }
    dirname_of(home);
    if (!join_path(home, L"runtime\\pythonw.exe", python, PATH_CAP)) {
        MessageBoxW(NULL, L"ReadOut installation path is too long.", L"ReadOut", MB_ICONERROR);
        return 1;
    }
    rest = args_after_exe(GetCommandLineW());
    cmdline[0] = L'\0';
    ok = append_w(cmdline, CMD_CAP, L"\"")
         && append_w(cmdline, CMD_CAP, python)
         && append_w(cmdline, CMD_CAP, L"\" -m readout");
    if (ok && rest && rest[0]) {
        ok = append_w(cmdline, CMD_CAP, L" ") && append_w(cmdline, CMD_CAP, rest);
    }
    if (!ok) {
        MessageBoxW(NULL, L"ReadOut command line is too long.", L"ReadOut", MB_ICONERROR);
        return 1;
    }

    SetCurrentDirectoryW(home);
    SetEnvironmentVariableW(L"READOUT_HOME", home);
    SetEnvironmentVariableW(L"PYTHONNOUSERSITE", L"1");
    SetEnvironmentVariableW(L"HF_HUB_OFFLINE", L"1");
    SetEnvironmentVariableW(L"HF_HUB_DISABLE_TELEMETRY", L"1");

    STARTUPINFOW startup;
    PROCESS_INFORMATION process;
    ZeroMemory(&startup, sizeof(startup));
    startup.cb = sizeof(startup);
    ZeroMemory(&process, sizeof(process));

    if (!CreateProcessW(python, cmdline, NULL, NULL, FALSE, CREATE_NO_WINDOW,
                        NULL, home, &startup, &process)) {
        wchar_t message[1024];
        wchar_t err_text[32];
        format_ulong(GetLastError(), err_text, 32);
        message[0] = L'\0';
        append_w(message, 1024, L"ReadOut could not start the bundled Python.\n");
        append_w(message, 1024, python);
        append_w(message, 1024, L"\nWindows error ");
        append_w(message, 1024, err_text);
        MessageBoxW(NULL, message, L"ReadOut", MB_ICONERROR);
        return 1;
    }

    WaitForSingleObject(process.hProcess, INFINITE);
    DWORD code = 0;
    GetExitCodeProcess(process.hProcess, &code);
    CloseHandle(process.hThread);
    CloseHandle(process.hProcess);
    if (code != 0) {
        show_failure(home, code);
    }
    return (int)code;
}
