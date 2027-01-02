# Opens the Windows Firewall for AI Station so other devices on your LAN can reach the API
# (and optionally the control/dashboard port).
#
#   .\setup-lan.ps1                              allow 0.0.0.0 on Private + Domain networks (ports 8003, 8013)
#   .\setup-lan.ps1 -ListenAddress 192.168.1.20  allow one specific interface IP on Private + Domain networks
#   .\setup-lan.ps1 -AllowPublic                 also allow the Public network profile (opt-in)
#   .\setup-lan.ps1 -Port 8003 -ApiOnly          open only the OpenAI API port
#   .\setup-lan.ps1 -Check                       exit 0 if managed rules match, else 2
#   .\setup-lan.ps1 -Remove                      remove managed AI Station firewall rules
param(
    [ValidateRange(1, 65535)][int]$Port = 8003,
    [ValidateRange(1, 65535)][int]$StationPort = 8013,
    [string]$ListenAddress = '0.0.0.0',
    [switch]$ApiOnly,
    [switch]$AllowPublic,
    [switch]$Check,
    [switch]$Remove
)

$ErrorActionPreference = 'Stop'
$AnyAddress = '0.0.0.0'
$MarkerPrefix = 'Managed by setup-lan.ps1; AI Station LAN TCP'

function Test-IPv4([string]$Address) {
    $parsed = $null
    return $Address -match '^\d+\.\d+\.\d+\.\d+$' -and [System.Net.IPAddress]::TryParse($Address, [ref]$parsed)
}

function Assert-ListenAddress([string]$Address) {
    if (-not (Test-IPv4 $Address)) { throw "ListenAddress must be an IPv4 address, got '$Address'." }
    if ($Address -eq $AnyAddress) { return }
    if ($Address -like '127.*') { throw 'A loopback address needs no firewall rule.' }
    $own = @(Get-NetIPAddress -AddressFamily IPv4 -IPAddress $Address -ErrorAction SilentlyContinue)
    if ($own.Count -eq 0) { throw "This PC has no IPv4 address $Address." }
}

function Assert-Administrator {
    $identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    if (-not ([Security.Principal.WindowsPrincipal]$identity).IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
        throw 'Run this script from an elevated Administrator PowerShell.'
    }
}

$Targets = @(@{ Name = "AIStation-LAN-API-$Port"; Display = "AI Station API ($Port)"; Port = $Port })
if (-not $ApiOnly) {
    $Targets += @{ Name = "AIStation-LAN-Control-$StationPort"; Display = "AI Station Control ($StationPort)"; Port = $StationPort }
}

function Get-ManagedRule([string]$RuleName, [string]$DisplayName, [string]$Marker) {
    $rule = Get-NetFirewallRule -Name $RuleName -ErrorAction SilentlyContinue
    if (-not $rule) {
        $rule = Get-NetFirewallRule -DisplayName $DisplayName -ErrorAction SilentlyContinue
    }
    if ($rule -and $rule.Description -and $rule.Description -ne $Marker -and ($rule.Description -notlike "$MarkerPrefix*")) {
        throw "A firewall rule named '$($rule.DisplayName)' exists but was not created by AI Station; nothing changed."
    }
    return $rule
}

function Test-ManagedRule($Rule, [int]$ExpectedPort, [string]$Address) {
    if (-not $Rule -or "$($Rule.Enabled)" -ne 'True' -or "$($Rule.Direction)" -ne 'Inbound' -or "$($Rule.Action)" -ne 'Allow') { return $false }
    $pf = Get-NetFirewallPortFilter -AssociatedNetFirewallRule $Rule
    $af = Get-NetFirewallAddressFilter -AssociatedNetFirewallRule $Rule
    if (-not (@($pf.Protocol) -contains 'TCP') -or "$(@($pf.LocalPort)[0])" -ne "$ExpectedPort") { return $false }
    $local = @($af.LocalAddress)[0]
    $actualAddr = if (-not $local -or $local -eq 'Any') { $AnyAddress } else { "$local" }
    if ($actualAddr -ne $Address) { return $false }
    $wantedProfile = if ($AllowPublic) { 0 } else { 3 }
    return ([int]$Rule.Profile) -eq $wantedProfile
}

try {
    if ($Check -and $Remove) { throw 'Choose only one of -Check or -Remove.' }
    if (-not $Check) { Assert-Administrator }

    if ($Remove) {
        foreach ($entry in $Targets) {
            $marker = "$MarkerPrefix $($entry.Port)"
            $rule = Get-ManagedRule $entry.Name $entry.Display $marker
            if ($rule) {
                Remove-NetFirewallRule -Name $rule.Name | Out-Null
                Write-Host "Removed Windows firewall rule '$($entry.Display)'."
            }
        }
        exit 0
    }

    Assert-ListenAddress $ListenAddress

    if ($Check) {
        $allOk = $true
        foreach ($entry in $Targets) {
            $marker = "$MarkerPrefix $($entry.Port)"
            $rule = Get-ManagedRule $entry.Name $entry.Display $marker
            $ok = Test-ManagedRule $rule $entry.Port $ListenAddress
            Write-Host "Firewall rule '$($entry.Display)' for $($ListenAddress):$($entry.Port): $ok"
            if (-not $ok) { $allOk = $false }
        }
        if ($allOk) { exit 0 } else { exit 2 }
    }

    foreach ($entry in $Targets) {
        $marker = "$MarkerPrefix $($entry.Port)"
        $rule = Get-ManagedRule $entry.Name $entry.Display $marker
        if ($rule) { Remove-NetFirewallRule -Name $rule.Name | Out-Null }
        $common = @{
            Name = $entry.Name
            DisplayName = $entry.Display
            Description = $marker
            Direction = 'Inbound'
            Protocol = 'TCP'
            LocalPort = $entry.Port
            Action = 'Allow'
            Enabled = 'True'
        }
        if ($ListenAddress -eq $AnyAddress) {
            if ($AllowPublic) {
                New-NetFirewallRule @common -Profile Any | Out-Null
            } else {
                New-NetFirewallRule @common -Profile Domain, Private | Out-Null
            }
        } else {
            if ($AllowPublic) {
                New-NetFirewallRule @common -LocalAddress $ListenAddress -Profile Any | Out-Null
            } else {
                New-NetFirewallRule @common -LocalAddress $ListenAddress -Profile Domain, Private | Out-Null
            }
        }
        Write-Host "Opened Windows firewall rule '$($entry.Display)' for $($ListenAddress):$($entry.Port)."
    }
} catch {
    Write-Error $_
    exit 1
}
