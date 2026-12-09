param(
    [string]$Destination = (Join-Path (Get-Location) 'practice3')
)

$ErrorActionPreference = 'Stop'
$base = 'https://git.sourcecraft.dev/practicum/ap-physiclaai-3.git'
$revision = 'ac5cd20a16693c60f4f2a32442ea7b2aba625b3d'
$target = [System.IO.Path]::GetFullPath($Destination)

if (Test-Path -LiteralPath $target) {
    throw "Папка уже существует. Выберите новый путь: $target"
}

function Invoke-Git {
    & git @args
    if ($LASTEXITCODE -ne 0) {
        throw "Команда git завершилась с ошибкой: $($args -join ' ')"
    }
}

Invoke-Git init --quiet $target
Invoke-Git -C $target -c 'http.sslBackend=openssl' fetch --quiet --depth 1 $base $revision
Invoke-Git -C $target checkout --quiet --detach FETCH_HEAD
Invoke-Git -C $target apply (Join-Path $PSScriptRoot 'local.patch')

foreach ($file in 'collect_data.py', 'train_bc.py', 'inference.py', 'visualize_episode.py') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $target
}

Write-Output "Проект готов в $target"
