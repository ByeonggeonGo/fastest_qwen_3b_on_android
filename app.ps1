$ErrorActionPreference = 'Stop'
if (-not $env:JAVA_HOME) { $env:JAVA_HOME = "$env:ProgramFiles\Android\Android Studio\jbr" }
if (-not $env:ANDROID_HOME) { $env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk" }

& "$PSScriptRoot\android\gradlew.bat" -p "$PSScriptRoot\android" assembleRelease --quiet
if ($LASTEXITCODE) { exit 1 }

adb shell mkdir -p /data/local/tmp/g8
adb push --sync "$PSScriptRoot\qwen3b.g8" "$PSScriptRoot\qwen.tok" /data/local/tmp/g8/
adb install -r "$PSScriptRoot\android\app\build\outputs\apk\release\app-release.apk"
if ($LASTEXITCODE) { exit 1 }
adb shell am start -n local.g8.chat/.MainActivity
