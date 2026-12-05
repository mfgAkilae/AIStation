param(
    [int]$Port = 8003,
    [int]$StationPort = 8013,
    [switch]$Remove
)

$Ports = @(
    @{ Name = "AI Station API ($Port)"; Port = $Port },
    @{ Name = "AI Station Control ($StationPort)"; Port = $StationPort }
)

foreach ($entry in $Ports) {
    $RuleName = $entry.Name
    $LocalPort = $entry.Port
    $existing = Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
    if ($existing) {
        Remove-NetFirewallRule -DisplayName $RuleName | Out-Null
    }
    if (-not $Remove) {
        New-NetFirewallRule `
            -DisplayName $RuleName `
            -Direction Inbound `
            -Protocol TCP `
            -LocalPort $LocalPort `
            -Action Allow `
            -Profile Private | Out-Null
        Write-Host "Opened Windows Private firewall rule '$RuleName' on TCP port $LocalPort."
    } else {
        Write-Host "Removed Windows firewall rule '$RuleName'."
    }
}
