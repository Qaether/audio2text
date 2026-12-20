' audio2text Windows headless launcher (no console window)
' Usage: wscript.exe //nologo launch_windows.vbs [app|overlay|web]

Option Explicit

Dim fso, shell, scriptDir, repoRoot, pythonwPath, mode, args, cmd
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

scriptDir = fso.GetParentFolderName(WScript.ScriptFullName)
repoRoot = fso.GetParentFolderName(scriptDir)
pythonwPath = repoRoot & "\.venv\Scripts\pythonw.exe"

If Not fso.FileExists(pythonwPath) Then
    MsgBox "audio2text virtual environment (.venv) was not found." & vbCrLf & _
           "Please run scripts\install_windows.ps1 first.", _
           vbExclamation, "audio2text Launcher Error"
    WScript.Quit 1
End If

mode = "app"
If WScript.Arguments.Count > 0 Then
    mode = LCase(Trim(WScript.Arguments(0)))
End If

Select Case mode
    Case "overlay"
        args = "-m audio2text.desktop.launcher --always-on-top --overlay --browser-fallback --env-dir """ & repoRoot & """"
    Case "web"
        args = "-m audio2text.web.cli --open --env-dir """ & repoRoot & """"
    Case Else
        args = "-m audio2text.desktop.launcher --browser-fallback --env-dir """ & repoRoot & """"
End Select

shell.CurrentDirectory = repoRoot
cmd = """" & pythonwPath & """ " & args
shell.Run cmd, 0, False
