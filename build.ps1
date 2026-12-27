param([Parameter(Mandatory)][string]$Model, [switch]$Bench)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.Encoding]::UTF8

$ndk = "$env:LOCALAPPDATA\Android\Sdk\ndk\28.2.13676358"
$cxx = "$ndk\toolchains\llvm\prebuilt\windows-x86_64\bin\aarch64-linux-android31-clang++.cmd"
$dir = '/data/local/tmp/g8'
$name = Split-Path $Model -Leaf

& $cxx -std=c++20 -O3 '-march=armv8.2-a+dotprod+fp16' -Wall -Wextra -static-libstdc++ `
    "$PSScriptRoot\inference.cpp" -o "$PSScriptRoot\inference"
if ($LASTEXITCODE) { exit 1 }

adb shell mkdir -p $dir
adb push "$PSScriptRoot\inference" "$dir/"
adb shell chmod 755 "$dir/inference"

adb push --sync $Model "$dir/"
if (Test-Path "$PSScriptRoot\qwen.tok") { adb push --sync "$PSScriptRoot\qwen.tok" "$dir/" }

$opt = if ($Bench) { '--bench' } else { '' }
adb shell "$dir/inference $dir/$name $opt"
