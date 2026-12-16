#if defined(_WIN32)

#include <windows.h>
#include <delayimp.h>
#include <cstring>

// Redirects delay-loaded NODE.EXE N-API imports to whichever host process loaded this addon
// (node.exe for CLI/Vitest or electron.exe / ComparaNori.exe for desktop runtime).
static FARPROC WINAPI cnori_delay_load_hook(unsigned int event, PDelayLoadInfo info) {
  if (event != dliNotePreLoadLibrary) {
    return nullptr;
  }
  if (info != nullptr && info->szDll != nullptr && _stricmp(info->szDll, "node.exe") == 0) {
    return reinterpret_cast<FARPROC>(GetModuleHandleW(nullptr));
  }
  return nullptr;
}

extern "C" const PfnDliHook __pfnDliNotifyHook2 = cnori_delay_load_hook;

#endif
