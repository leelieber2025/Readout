' Fallback launcher if SmartScreen blocks ReadOut.exe. No console window.
Option Explicit
Dim fso, shell, folder, env, command
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = folder
Set env = shell.Environment("PROCESS")
env("READOUT_HOME") = folder
env("PYTHONNOUSERSITE") = "1"
env("HF_HUB_OFFLINE") = "1"
env("HF_HUB_DISABLE_TELEMETRY") = "1"
command = """" & folder & "\runtime\pythonw.exe"" -m readout"
Dim i
For i = 0 To WScript.Arguments.Count - 1
  command = command & " """ & WScript.Arguments(i) & """"
Next
shell.Run command, 0, False
