# Launches the app, waits, and saves a screenshot of the primary screen.
param([string]$Exe, [string]$Out)
Add-Type -AssemblyName System.Windows.Forms, System.Drawing
$p = Start-Process -FilePath $Exe -PassThru
Start-Sleep -Seconds 25
$b = [System.Windows.Forms.Screen]::PrimaryScreen.Bounds
$bmp = New-Object System.Drawing.Bitmap $b.Width, $b.Height
$g = [System.Drawing.Graphics]::FromImage($bmp)
$g.CopyFromScreen($b.Location, [System.Drawing.Point]::Empty, $b.Size)
$bmp.Save($Out, [System.Drawing.Imaging.ImageFormat]::Png)
$alive = -not $p.HasExited
if ($alive) { Stop-Process -Id $p.Id -Force }
Write-Host "App was running after 25s: $alive"
if (-not $alive) { exit 1 }
