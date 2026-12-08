# Plan B if Google refuses to sign in inside the automated window
# ("This browser or app may not be secure"):
#   1) Close all Chrome windows, then run:  .\start_chrome.ps1
#      (a normal Chrome window opens; sign in to Google there)
#   2) python agent.py --cdp http://localhost:9222
$profileDir = if ($env:CHROME_PROFILE) { $env:CHROME_PROFILE } else { Join-Path $env:USERPROFILE ".meet-agent\chrome-profile" }
New-Item -ItemType Directory -Force -Path $profileDir | Out-Null

$candidates = @(
  "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
  "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe",
  "$env:LocalAppData\Google\Chrome\Application\chrome.exe"
)
$chrome = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $chrome) { Write-Error "Google Chrome was not found. Install it from https://www.google.com/chrome/"; exit 1 }

Start-Process $chrome -ArgumentList "--remote-debugging-port=9222", "--user-data-dir=`"$profileDir`"", "https://calendar.google.com"
Write-Host "Chrome started with remote debugging on port 9222 (profile: $profileDir)."
Write-Host "Sign in to Google in that window, then run:  python agent.py --cdp http://localhost:9222"
