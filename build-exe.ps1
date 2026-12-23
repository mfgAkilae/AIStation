# Builds AI-Station (--onedir, no console window, PE version metadata, no UPX) with PyInstaller,
# optionally compiling the PyInstaller bootloader from source via MSVC, and packages it into a
# per-user Inno Setup 6 installer when -Release is passed.
#   .\build-exe.ps1                       build .\dist\AI-Station\AI-Station.exe (+ _internal\)
#   .\build-exe.ps1 -CompileBootloader    compile PyInstaller bootloader from source with MSVC
#   .\build-exe.ps1 -Release              build --onedir + dist\AI-Station-Setup-<version>.exe + .sha256
#   .\build-exe.ps1 -SkipTests            skip the unit tests before building
param(
    [switch]$Release,
    [switch]$CompileBootloader,
    [switch]$SkipTests,
    [string]$Python = 'python',
    [string]$InnoCompiler = ''
)
$ErrorActionPreference = 'Stop'
Set-Location $PSScriptRoot

function Import-MsvcEnv {
    if (Get-Command cl.exe -ErrorAction SilentlyContinue) {
        return $true
    }
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    if (-not (Test-Path -LiteralPath $vswhere)) {
        return $false
    }
    $installPath = (& $vswhere -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
    if (-not $installPath) {
        return $false
    }
    $vcvars = Join-Path $installPath 'VC\Auxiliary\Build\vcvars64.bat'
    if (-not (Test-Path -LiteralPath $vcvars)) {
        return $false
    }
    Write-Host "Loading MSVC x64 toolchain from $vcvars"
    $lines = & cmd.exe /d /c "`"$vcvars`" >nul 2>&1 && set"
    if ($LASTEXITCODE -ne 0) {
        return $false
    }
    foreach ($line in $lines) {
        $idx = $line.IndexOf('=')
        if ($idx -gt 0) {
            $name = $line.Substring(0, $idx)
            $val = $line.Substring($idx + 1)
            [System.Environment]::SetEnvironmentVariable($name, $val, 'Process')
        }
    }
    return [bool](Get-Command cl.exe -ErrorAction SilentlyContinue)
}

function Find-InnoSetupCompiler {
    if ($InnoCompiler -and (Test-Path -LiteralPath $InnoCompiler)) { return $InnoCompiler }
    if ($env:INNO_SETUP_ISCC -and (Test-Path -LiteralPath $env:INNO_SETUP_ISCC)) { return $env:INNO_SETUP_ISCC }
    $cmd = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $cmd2 = Get-Command iscc -ErrorAction SilentlyContinue
    if ($cmd2) { return $cmd2.Source }
    $candidates = @(
        (Join-Path ${env:ProgramFiles(x86)} 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:ProgramFiles 'Inno Setup 6\ISCC.exe'),
        (Join-Path $env:LOCALAPPDATA 'Programs\Inno Setup 6\ISCC.exe')
    )
    foreach ($regPath in @(
        'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
        'HKLM:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1',
        'HKLM:\Software\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall\Inno Setup 6_is1'
    )) {
        try {
            $loc = (Get-ItemProperty -LiteralPath $regPath -ErrorAction Stop).InstallLocation
            if ($loc) { $candidates += (Join-Path $loc 'ISCC.exe') }
        } catch {}
    }
    foreach ($cand in $candidates) {
        if ($cand -and (Test-Path -LiteralPath $cand)) {
            return $cand
        }
    }
    return $null
}

$build = Join-Path $PSScriptRoot '.build'
$venvDir = Join-Path $build 'venv'
$venvPython = Join-Path $venvDir 'Scripts\python.exe'
if (-not (Test-Path -LiteralPath $venvPython)) {
    & $Python -m venv $venvDir
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the build venv.' }
}

# Exact versions and checksums, so the same commit always builds with the same tools.
$requirements = Join-Path $PSScriptRoot 'packaging\build-requirements.txt'
$requirementsHash = (Get-FileHash -LiteralPath $requirements -Algorithm SHA256).Hash
function Install-BuildTools {
    & $venvPython -m pip install --quiet --disable-pip-version-check --require-hashes -r $requirements
    if ($LASTEXITCODE -ne 0) { throw 'Could not install the pinned build tools.' }
}

$bootloaderStamp = Join-Path $venvDir '.bootloader-compiled'
$wantBootloader = $CompileBootloader -or $Release
if ($wantBootloader) {
    $needCompile = $CompileBootloader -or (-not (Test-Path -LiteralPath $bootloaderStamp)) -or
        -not (Get-Content -LiteralPath $bootloaderStamp -Raw).Contains($requirementsHash)
    if ($needCompile) {
        $hasMsvc = Import-MsvcEnv
        if (-not $hasMsvc) {
            if ($CompileBootloader) {
                throw 'MSVC C++ toolchain (Visual Studio / Build Tools with C++ workload) is required for -CompileBootloader.'
            }
            Write-Warning 'MSVC C++ toolchain not found locally; falling back to prebuilt PyInstaller wheel.'
            Install-BuildTools
        } else {
            Write-Host 'Compiling PyInstaller bootloader from source with MSVC...'
            $env:PYINSTALLER_COMPILE_BOOTLOADER = '1'
            Install-BuildTools
            # Without build isolation the source build uses the pinned tools instead of fetching the latest ones.
            & $venvPython -m pip install --disable-pip-version-check --require-hashes --no-deps --no-build-isolation --no-binary=pyinstaller --no-cache-dir --force-reinstall -r $requirements
            if ($LASTEXITCODE -ne 0) { throw 'Failed to compile PyInstaller bootloader from source.' }
            $bootInfo = (& $venvPython -c "import datetime, hashlib, pathlib, pefile, PyInstaller; p = pathlib.Path(PyInstaller.__file__).parent / 'bootloader' / 'Windows-64bit-intel' / 'runw.exe'; pe = pefile.PE(str(p)); ts = datetime.datetime.fromtimestamp(pe.FILE_HEADER.TimeDateStamp, datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%SZ'); h = hashlib.sha256(p.read_bytes()).hexdigest(); print(f'{p}|{ts}|{pe.OPTIONAL_HEADER.MajorLinkerVersion}.{pe.OPTIONAL_HEADER.MinorLinkerVersion}|{h}')").Trim()
            if (-not $bootInfo) { throw 'Compiled PyInstaller bootloader (runw.exe) not found after source build.' }
            $parts = $bootInfo -split '\|'
            Write-Host "Compiled bootloader: $($parts[0]) (PE UTC $($parts[1]), MSVC linker $($parts[2]), SHA256 $($parts[3].Substring(0, 16))...)"
            Set-Content -LiteralPath $bootloaderStamp -Value "$($parts[3])  $($parts[1])  linker=$($parts[2])  tools=$requirementsHash" -Encoding ascii
        }
    } else {
        Write-Host "Reusing locally compiled PyInstaller bootloader ($bootloaderStamp)"
    }
} else {
    Install-BuildTools
}

if (-not $SkipTests) {
    & $venvPython -m unittest discover -s tests
    if ($LASTEXITCODE -ne 0) { throw 'Tests failed; no exe built.' }
}

$version = (& $venvPython -c "import ai_station; print(ai_station.__version__)").Trim()
if ($LASTEXITCODE -ne 0 -or -not $version) { throw 'Could not read ai_station.__version__.' }
$fileVersion = (& $venvPython -c "import importlib.util; spec = importlib.util.spec_from_file_location('mvi', r'windows\make_version_info.py'); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); print('.'.join(map(str, m.parse_version_quad('$version'))))").Trim()
if ($LASTEXITCODE -ne 0 -or -not $fileVersion) { throw 'Could not derive 4-part Windows file version.' }

$icon = Join-Path $build 'ai-station.ico'
& $venvPython make_icon.py $icon
if ($LASTEXITCODE -ne 0) { throw 'Could not render the icon.' }

$versionFile = Join-Path $build 'version_info.txt'
& $venvPython (Join-Path $PSScriptRoot 'windows\make_version_info.py') $versionFile --version $version
if ($LASTEXITCODE -ne 0) { throw 'Could not generate Windows PE version info.' }

$distDir = Join-Path $PSScriptRoot 'dist'
& $venvPython -m PyInstaller --noconfirm --clean --onedir --windowed --noupx `
    --name 'AI-Station' --icon $icon --version-file $versionFile `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\dashboard.html');ai_station" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\dashboard.css');ai_station" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\dashboard.js');ai_station" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\gpu_images');ai_station\gpu_images" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\setup-lan.ps1');ai_station" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\templates\gemma4-canonical-2026-07-09.jinja');ai_station\templates" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\engines\basalt_runner.py');ai_station\engines" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\engines\basalt_ista.py');ai_station\engines" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\engines\betta.py');ai_station\engines" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\engines\strata_runner.py');ai_station\engines" `
    --add-data "$(Join-Path $PSScriptRoot 'ai_station\engines\q27_runner.py');ai_station\engines" `
    --distpath $distDir `
    --workpath (Join-Path $build 'work') --specpath $build `
    run-station.py
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller failed.' }

$appDir = Join-Path $distDir 'AI-Station'
$exe = Join-Path $appDir 'AI-Station.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "Expected built executable missing: $exe" }
foreach ($asset in 'dashboard.html', 'dashboard.css', 'dashboard.js') {
    if (-not (Test-Path -LiteralPath (Join-Path $appDir "_internal\ai_station\$asset"))) {
        throw "Expected --onedir data file missing: $appDir\_internal\ai_station\$asset"
    }
}
foreach ($image in Get-ChildItem -Path (Join-Path $PSScriptRoot 'ai_station\gpu_images\*.webp')) {
    if (-not (Test-Path -LiteralPath (Join-Path $appDir "_internal\ai_station\gpu_images\$($image.Name)"))) {
        throw "Missing bundled GPU image $($image.Name)"
    }
}
$vi = (Get-Item -LiteralPath $exe).VersionInfo
$dirMb = [math]::Round(((Get-ChildItem -LiteralPath $appDir -Recurse -File | Measure-Object -Property Length -Sum).Sum) / 1MB, 1)
Write-Host "Built:   $exe (bundle $dirMb MB, FileVersion=$($vi.FileVersion), ProductName=$($vi.ProductName))"

if ($Release) {
    $iscc = Find-InnoSetupCompiler
    if (-not $iscc) {
        throw 'Inno Setup 6 compiler (ISCC.exe) not found. Install Inno Setup 6 (e.g. winget install JRSoftware.InnoSetup or choco install innosetup).'
    }
    $iss = Join-Path $PSScriptRoot 'windows\ai-station.iss'
    $baseName = "AI-Station-Setup-$version"
    Write-Host "Building Inno Setup installer via $iscc ..."
    & $iscc `
        "/DMyAppVersion=$version" `
        "/DMyAppFileVersion=$fileVersion" `
        "/DMySourceDir=$appDir" `
        "/DMyIconFile=$icon" `
        "/DMyOutputDir=$distDir" `
        "/DMyOutputBaseFilename=$baseName" `
        $iss
    if ($LASTEXITCODE -ne 0) { throw 'Inno Setup compilation failed.' }

    $setup = Join-Path $distDir "$baseName.exe"
    if (-not (Test-Path -LiteralPath $setup)) { throw "Expected Inno Setup output missing: $setup" }
    $hash = (Get-FileHash -LiteralPath $setup -Algorithm SHA256).Hash.ToLower()
    Set-Content -LiteralPath "$setup.sha256" -Value "$hash  $(Split-Path $setup -Leaf)" -Encoding ascii
    $setupVi = (Get-Item -LiteralPath $setup).VersionInfo
    Write-Host "Release: $setup ($([math]::Round((Get-Item -LiteralPath $setup).Length / 1MB, 2)) MB, FileVersion=$($setupVi.FileVersion))"
    Write-Host "SHA256:  $hash"
}
