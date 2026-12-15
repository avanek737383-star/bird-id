$ErrorActionPreference = 'Continue'
Set-Location 'C:\AI\bird-id'
# Single instance: if the port already answers, do nothing.
try {
  $r = Invoke-WebRequest -Uri 'http://100.64.20.50:8489/health' -TimeoutSec 3 -UseBasicParsing
  if ($r.StatusCode -eq 200) { exit 0 }
} catch {}
& 'C:\Users\Owner\AppData\Local\Programs\Python\Python311\python.exe' -u 'C:\AI\bird-id\worker.py' *>> 'C:\AI\bird-id\worker.log'
