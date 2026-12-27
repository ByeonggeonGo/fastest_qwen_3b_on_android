param([string]$Prompt, [string]$Model = 'qwen3b.g8', [double]$Temp = 0.7)
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$cmd = "cd /data/local/tmp/g8 && ./inference $Model qwen.tok -t $Temp"
if ($Prompt) {
    $quoted = "'" + $Prompt.Replace("'", "'\''") + "'"
    if ($PSVersionTable.PSVersion.Major -lt 7) { $quoted = $quoted.Replace('"', '\"') }
    adb shell "$cmd -p $quoted"
} else {
    adb shell -t $cmd
}
