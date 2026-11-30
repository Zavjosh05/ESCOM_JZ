<#
.SYNOPSIS
  Empaqueta un sketch que usa RobotESCOM en un .zip que compila sin instalar nada.

.DESCRIPTION
  Copia el sketch a una carpeta temporal, mete una copia de la libreria en
  <sketch>/src/RobotESCOM/ y cambia
      #include <RobotESCOM.h>   ->   #include "src/RobotESCOM/RobotESCOM.h"
  en los .ino/.h/.cpp de la raiz del sketch. El sketch original NO se modifica.

.EXAMPLE
  .\exportar_entrega.ps1 -Sketch "..\P3\Practicas\P2_Mapeo\P2_Mapeo"
  .\exportar_entrega.ps1 -Sketch "..\P3\Practicas\P2_Mapeo\P2_Mapeo" -Salida "C:\Users\josh\Desktop\entrega.zip"
#>
param(
  [Parameter(Mandatory = $true)][string]$Sketch,
  [string]$Salida
)
$ErrorActionPreference = "Stop"

$sketchDir = (Resolve-Path $Sketch).Path
$nombre = Split-Path $sketchDir -Leaf
if (-not (Test-Path (Join-Path $sketchDir "$nombre.ino"))) {
  throw "No encontre $nombre.ino dentro de $sketchDir (la carpeta y el .ino deben llamarse igual)"
}
$libDir = Join-Path $PSScriptRoot "RobotESCOM"
if (-not $Salida) { $Salida = Join-Path (Split-Path $sketchDir -Parent) "$nombre.zip" }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("entrega_" + [guid]::NewGuid().ToString("N"))
$dest = Join-Path $tmp $nombre
try {
  Copy-Item $sketchDir $dest -Recurse
  $srcLib = Join-Path $dest "src\RobotESCOM"
  New-Item -ItemType Directory -Force $srcLib | Out-Null
  Copy-Item (Join-Path $libDir "src\*") $srcLib -Recurse

  $cambiados = 0
  Get-ChildItem $dest -File | Where-Object { $_.Extension -in ".ino", ".h", ".cpp" } | ForEach-Object {
    $texto = [IO.File]::ReadAllText($_.FullName)
    $nuevo = $texto -replace '#include\s*<RobotESCOM\.h>', '#include "src/RobotESCOM/RobotESCOM.h"'
    if ($nuevo -ne $texto) {
      [IO.File]::WriteAllText($_.FullName, $nuevo, (New-Object Text.UTF8Encoding($false)))
      $cambiados++
    }
  }
  if ($cambiados -eq 0) { Write-Warning "Ningun archivo incluye <RobotESCOM.h>; se empaqueta igual." }

  $version = (Select-String -Path (Join-Path $libDir "library.properties") -Pattern '^version=(.*)$').Matches[0].Groups[1].Value
  if (Test-Path $Salida) { Remove-Item $Salida -Confirm:$false }
  Compress-Archive -Path $dest -DestinationPath $Salida
  Write-Host "Listo: $Salida  (RobotESCOM $version, $cambiados archivo(s) con el include cambiado)"
}
finally {
  if (Test-Path $tmp) { Remove-Item $tmp -Recurse -Force -Confirm:$false }
}
