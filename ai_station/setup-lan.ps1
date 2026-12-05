param(
    [int]$Port = 8003,
    [switch]$Remove
)

$RuleName = "AI Station API ($Port)"
$existing = Get-NetFirewallRule -DisplayName $RuleName -ErrorAction SilentlyContinue
if ($existing) {
    Remove-NetFirewallRule -DisplayName $RuleName | Out-Null
}
if (-not $Remove) {
    New-NetFirewallRule `
        -DisplayName $RuleName `
        -Direction Inbound `
        -Protocol TCP `
        -LocalPort $Port `
        -Action Allow `
        -Profile Private | Out-Null
    Write-Host "Opened Windows Private firewall rule '$RuleName' on TCP port $Port."
} else {
    Write-Host "Removed Windows firewall rule '$RuleName'."
}
