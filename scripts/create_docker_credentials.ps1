param(
    [Parameter(Mandatory = $true)]
    [string]$OutputFile,

    [string]$ConfigFile
)

$ErrorActionPreference = "Stop"

function Write-Utf8NoBom {
    param(
        [string]$Path,
        [string]$Content
    )

    $encoding = New-Object System.Text.UTF8Encoding($false)
    [IO.File]::WriteAllText($Path, $Content, $encoding)
}

function Resolve-ConfigFile {
    if ($ConfigFile) {
        return $ConfigFile
    }

    $knownDocuments = [Environment]::GetFolderPath("MyDocuments")
    $candidates = @(
        (Join-Path $knownDocuments "lampyre.conf"),
        (Join-Path $env:USERPROFILE "Documents\lampyre.conf"),
        (Join-Path $env:USERPROFILE "OneDrive\Documents\lampyre.conf"),
        (Join-Path $env:USERPROFILE "Mes documents\lampyre.conf")
    ) | Select-Object -Unique
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            return $candidate
        }
    }
    return $candidates[0]
}

function Read-ConfigCredentials {
    param([string]$Path)

    if (-not (Test-Path -LiteralPath $Path)) {
        return $null
    }

    $text = Get-Content -LiteralPath $Path -Raw
    if ($text.TrimStart().StartsWith("{")) {
        $json = $text | ConvertFrom-Json
        $candidateUser = @($json.username, $json.login, $json.user) |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            Select-Object -First 1
        $candidatePassword = @($json.password, $json.pass, $json.motdepasse) |
            Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
            Select-Object -First 1
        if ($candidateUser -and $candidatePassword) {
            return @{
                username = [string]$candidateUser
                password = [string]$candidatePassword
            }
        }
    }

    $values = @{}
    $unkeyed = @()
    foreach ($line in Get-Content -LiteralPath $Path) {
        if ($line -match '^\s*[#;]' -or $line -match '^\s*\[.+\]\s*$' -or
            [string]::IsNullOrWhiteSpace($line)) {
            continue
        }
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_-]*)\s*[=:]\s*(.*?)\s*$') {
            $values[$matches[1].ToLowerInvariant()] = $matches[2].Trim('"').Trim("'")
        } elseif ($line -match '^\s*(\S+)\s+(\S.*)\s*$') {
            $unkeyed += @($matches[1], $matches[2])
        }
    }

    $candidateUser = @($values.login, $values.username, $values.user) |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
        Select-Object -First 1
    $candidatePassword = @($values.password, $values.pass, $values.motdepasse) |
        Where-Object { -not [string]::IsNullOrWhiteSpace($_) } |
        Select-Object -First 1
    if ($candidateUser -and $candidatePassword) {
        return @{
            username = [string]$candidateUser
            password = [string]$candidatePassword
        }
    }
    if ($unkeyed.Count -ge 2) {
        return @{
            username = [string]$unkeyed[0]
            password = [string]$unkeyed[1]
        }
    }
    throw "lampyre.conf a été trouvé, mais son format n'est pas reconnu."
}

$resolvedConfigFile = Resolve-ConfigFile
$credentials = Read-ConfigCredentials -Path $resolvedConfigFile
if ($credentials) {
    Write-Host "Identifiants chargés depuis : $resolvedConfigFile"
} else {
    Write-Host "Aucun lampyre.conf trouvé : création des identifiants."
    $username = Read-Host "Nom d'utilisateur public Caddy"
    $securePassword = Read-Host "Mot de passe public Caddy" -AsSecureString
    $password = [System.Net.NetworkCredential]::new("", $securePassword).Password
    $confirmation = [System.Net.NetworkCredential]::new(
        "",
        (Read-Host "Confirmez le mot de passe" -AsSecureString)
    ).Password
    if ($password -ne $confirmation) {
        throw "Les mots de passe ne correspondent pas."
    }

    $configDirectory = Split-Path -Parent $resolvedConfigFile
    New-Item -ItemType Directory -Force -Path $configDirectory | Out-Null
    $configContent = @"
login=$username
password=$password
"@
    Write-Utf8NoBom -Path $resolvedConfigFile -Content $configContent
    $credentials = @{
        username = $username
        password = $password
    }
}

if ([string]::IsNullOrWhiteSpace($credentials.username) -or
    $credentials.username -match '[\s:]') {
    throw "Le nom d'utilisateur ne doit être ni vide, ni contenir d'espaces ou deux-points."
}
if ($credentials.password.Length -lt 8) {
    throw "Le mot de passe doit contenir au moins 8 caractères."
}

$outputDirectory = Split-Path -Parent $OutputFile
New-Item -ItemType Directory -Force -Path $outputDirectory | Out-Null
$jsonContent = @{
    username = $credentials.username
    password = $credentials.password
} | ConvertTo-Json
Write-Utf8NoBom -Path $OutputFile -Content $jsonContent
