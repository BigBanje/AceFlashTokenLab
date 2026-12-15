<#
.SYNOPSIS
    Non-destructive installer for ACEFlashTokenLab into ComfyUI\custom_nodes.
.DESCRIPTION
    Creates a directory junction (default) or copies ACEFlashTokenLab into
    C:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\ACEFlashTokenLab
    without modifying ComfyUI core or ACEFlashStudio.
#>
param(
    [string]$ComfyCustomNodes = "C:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes",
    [switch]$Copy,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$Source = $PSScriptRoot
$Target = Join-Path $ComfyCustomNodes "ACEFlashTokenLab"

if ($Uninstall) {
    if (Test-Path $Target) {
        $item = Get-Item $Target -Force
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) {
            cmd /c rmdir "$Target"
        } else {
            Remove-Item -Recurse -Force $Target
        }
        Write-Host "Removed $Target"
    } else {
        Write-Host "Not installed at $Target"
    }
    exit 0
}

if (-not (Test-Path $ComfyCustomNodes)) {
    throw "ComfyUI custom_nodes folder not found: $ComfyCustomNodes"
}
if (Test-Path $Target) {
    throw "Target already exists: $Target. Re-run with -Uninstall first."
}

if ($Copy) {
    Copy-Item -Recurse -Force $Source $Target
    Write-Host "Copied ACEFlashTokenLab to $Target"
} else {
    New-Item -ItemType Junction -Path $Target -Target $Source | Out-Null
    Write-Host "Linked junction $Target -> $Source"
}
Write-Host "Restart ComfyUI to load the 'audio/ACE Flash Token Lab' nodes."
