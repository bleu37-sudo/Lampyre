[CmdletBinding()]
param(
    [Parameter(Mandatory = $true)]
    [string]$ContainerName,

    [string]$DockerCommand = "docker.exe"
)

$ErrorActionPreference = "Stop"

Add-Type -TypeDefinition @"
using System;
using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.InteropServices;

public static class LampyreDockerConsole
{
    private delegate bool ConsoleControlHandler(int controlType);

    private static readonly ConsoleControlHandler Handler = HandleConsoleControl;
    private static string dockerCommand;
    private static string containerName;
    private static int stopRequested;
    private static int cleanupStarted;
    private static string lastError;

    public static bool StopRequested
    {
        get { return stopRequested != 0; }
    }

    public static string LastError
    {
        get { return lastError; }
    }

    [DllImport("kernel32.dll", SetLastError = true)]
    private static extern bool SetConsoleCtrlHandler(ConsoleControlHandler handler, bool add);

    public static void Register(string command, string container)
    {
        dockerCommand = command;
        containerName = container;
        if (!SetConsoleCtrlHandler(Handler, true))
        {
            throw new Win32Exception(Marshal.GetLastWin32Error());
        }
    }

    private static bool HandleConsoleControl(int controlType)
    {
        System.Threading.Interlocked.Exchange(ref stopRequested, 1);
        StopAndRemoveContainer();
        return true;
    }

    public static void StopAndRemoveContainer()
    {
        if (System.Threading.Interlocked.Exchange(ref cleanupStarted, 1) != 0)
        {
            return;
        }
        RunDocker("stop -t 1 \"" + containerName + "\"");
        RunDocker("rm -f \"" + containerName + "\"");
    }

    private static void RunDocker(string arguments)
    {
        lastError = null;
        Process process = new Process();
        try
        {
            process.StartInfo = new ProcessStartInfo
            {
                FileName = dockerCommand,
                Arguments = arguments,
                UseShellExecute = false,
                CreateNoWindow = true,
                RedirectStandardOutput = true,
                RedirectStandardError = true
            };
            if (process.Start())
            {
                process.WaitForExit(2500);
                if (process.HasExited && process.ExitCode != 0)
                {
                    lastError = process.StandardError.ReadToEnd();
                }
            }
        }
        catch (Win32Exception error)
        {
            lastError = error.Message;
        }
        catch (InvalidOperationException error)
        {
            lastError = error.Message;
        }
        finally
        {
            process.Dispose();
        }
    }
}
"@

[LampyreDockerConsole]::Register($DockerCommand, $ContainerName)
Write-Host ""
Write-Host "[ACTIF] Gardez cette fenetre ouverte pendant l'utilisation de Lampyre."
Write-Host "[ARRET] Fermez cette fenetre ou appuyez sur Ctrl+C pour arreter et supprimer le conteneur."

try {
    while (-not [LampyreDockerConsole]::StopRequested) {
        $state = & $DockerCommand inspect --format '{{.State.Status}}' $ContainerName 2>$null
        if ($LASTEXITCODE -ne 0 -or $state -ne "running") {
            break
        }
        Start-Sleep -Milliseconds 500
    }
}
finally {
    if ([LampyreDockerConsole]::StopRequested) {
        [LampyreDockerConsole]::StopAndRemoveContainer()
        if (-not [string]::IsNullOrWhiteSpace([LampyreDockerConsole]::LastError)) {
            Write-Error "[ERREUR] L'arret du conteneur n'a pas pu etre confirme : $([LampyreDockerConsole]::LastError)"
        }
    }
}
