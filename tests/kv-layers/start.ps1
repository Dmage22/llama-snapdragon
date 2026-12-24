# Starts run.sh on its own, hidden, so that it goes on when the session that started it ends.
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$bash = @("$env:ProgramFiles\Git\bin\bash.exe", "$env:USERPROFILE\scoop\apps\git\current\bin\bash.exe", "$env:LOCALAPPDATA\Programs\Git\bin\bash.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $bash) { Write-Output "FAILED: no Git Bash found"; exit 1 }
$run = ((Join-Path $here 'run.sh') -replace '\\', '/')
$p = Start-Process -FilePath $bash -ArgumentList "`"$run`"" -WindowStyle Hidden -PassThru
Write-Output "started, process $($p.Id)"
