/* Start the bundled pythonw with no console. Forwards dropped files and arguments. */
#define UNICODE
#define _UNICODE
#include <string.h>
#include <windows.h>

static void dirname_of(wchar_t *path) {
    wchar_t *slash = wcsrchr(path, L'\\');
    if (slash) {
        *slash = L'\0';
    }
}

static void append_w(wchar_t *dest, size_t cap, const wchar_t *src) {
    size_t used = wcslen(dest);
    size_t index = 0;
    if (used >= cap) {
        dest[cap - 1] = L'\0';
        return;
    }
    while (src[index] && used + 1 < cap) {
        dest[used++] = src[index++];
    }
    dest[used] = L'\0';
}

static const wchar_t *args_after_exe(const wchar_t *command) {
    if (command[0] == L'"') {
        const wchar_t *end = wcschr(command + 1, L'"');
        if (!end) {
            return L"";
        }
        end++;
        while (*end == L' ') {
            end++;
        }
        return end;
    }
    while (*command && *command != L' ') {
        command++;
    }
    while (*command == L' ') {
        command++;
    }
    return command;
}

static void read_log_tail(const wchar_t *home, wchar_t *tail, size_t cap) {
    wchar_t path[MAX_PATH];
    char bytes[2400];
    DWORD start;
    DWORD size;
    DWORD read = 0;
    HANDLE file;
    const char *body;

    tail[0] = L'\0';
    lstrcpyW(path, home);
    append_w(path, MAX_PATH, L"\\readout.log");
    file = CreateFileW(path, GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE,
                       NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE) {
        append_w(tail, cap, L"(readout.log could not be read)");
        return;
    }
    size = GetFileSize(file, NULL);
    if (size == INVALID_FILE_SIZE || size == 0) {
        CloseHandle(file);
        append_w(tail, cap, L"(readout.log is empty)");
        return;
    }
    start = size > 1800 ? size - 1800 : 0;
    SetFilePointer(file, (LONG)start, NULL, FILE_BEGIN);
    if (!ReadFile(file, bytes, sizeof(bytes) - 1, &read, NULL)) {
        CloseHandle(file);
        append_w(tail, cap, L"(failed to read readout.log)");
        return;
    }
    CloseHandle(file);
    bytes[read] = '\0';
    body = bytes;
    if (start > 0) {
        const char *newline = strchr(body, '\n');
        if (newline && newline[1]) {
            body = newline + 1;
        }
    }
    if (!MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, body, -1, tail, (int)cap)) {
        MultiByteToWideChar(CP_ACP, 0, body, -1, tail, (int)cap);
    }
    tail[cap - 1] = L'\0';
}

static void show_failure(const wchar_t *home, DWORD code) {
    wchar_t message[4096];
    wchar_t tail[2000];
    wchar_t code_text[32];

    message[0] = L'\0';
    wsprintfW(code_text, L"%lu", code);
    append_w(message, 4096, L"ReadOut exited with code ");
    append_w(message, 4096, code_text);
    append_w(message, 4096, L".\n\n");
    read_log_tail(home, tail, 2000);
    append_w(message, 4096, tail);
    MessageBoxW(NULL, message, L"ReadOut", MB_ICONERROR);
}

int WINAPI WinMain(HINSTANCE instance, HINSTANCE prev, LPSTR command, int show) {
    wchar_t home[MAX_PATH];
    wchar_t python[MAX_PATH];
    wchar_t cmdline[32768];
    const wchar_t *rest;
    (void)instance;
    (void)prev;
    (void)command;
    (void)show;

    if (!GetModuleFileNameW(NULL, home, MAX_PATH)) {
        return 1;
    }
    dirname_of(home);
    wsprintfW(python, L"%s\\runtime\\pythonw.exe", home);
    rest = args_after_exe(GetCommandLineW());
    cmdline[0] = L'\0';
    append_w(cmdline, 32768, L"\"");
    append_w(cmdline, 32768, python);
    append_w(cmdline, 32768, L"\" -m readout");
    if (rest && rest[0]) {
        append_w(cmdline, 32768, L" ");
        append_w(cmdline, 32768, rest);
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
        wchar_t message[512];
        wsprintfW(message,
                  L"ReadOut could not start the bundled Python.\n%s\nWindows error %lu",
                  python, GetLastError());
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
