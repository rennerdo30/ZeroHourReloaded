# ZeroHourReloaded — Giant Battle Replay Benchmark PowerShell Wrapper
# Examples:
#   .\scripts\benchmark-replay.ps1 run
#   .\scripts\benchmark-replay.ps1 run --suite quick --res 2560x1440
#   .\scripts\benchmark-replay.ps1 record --out benchmarks\replays\twilight_flame_giant_battle.rep
#   .\scripts\benchmark-replay.ps1 discover --replay GeneralsReplays\GeneralsZH\1.04\Replays\15-07-24_2v2v2_Emkill_haker_HardAI_HardAI_HardAI_HardAI.rep
param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ForwardArgs
)

$script = Join-Path $PSScriptRoot "benchmark-replay.py"
if (-not $ForwardArgs -or $ForwardArgs.Count -eq 0) {
    $ForwardArgs = @("run")
}
& python $script @ForwardArgs
exit $LASTEXITCODE
