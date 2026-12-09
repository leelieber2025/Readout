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
Function QuoteArg(arg)
  Dim out, j, ch, slashes
  out = """"
  slashes = 0
  For j = 1 To Len(arg)
    ch = Mid(arg, j, 1)
    If ch = "\" Then
      slashes = slashes + 1
    ElseIf ch = """" Then
      out = out & String(slashes * 2 + 1, "\") & """"
      slashes = 0
    Else
      If slashes > 0 Then
        out = out & String(slashes, "\")
        slashes = 0
      End If
      out = out & ch
    End If
  Next
  If slashes > 0 Then
    out = out & String(slashes * 2, "\")
  End If
  QuoteArg = out & """"
End Function

command = QuoteArg(folder & "\runtime\pythonw.exe") & " -m readout"
Dim i
For i = 0 To WScript.Arguments.Count - 1
  command = command & " " & QuoteArg(WScript.Arguments(i))
Next
shell.Run command, 0, False
