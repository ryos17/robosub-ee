# Build the session audio (data/bench/v1) if it is missing, then check it against the hashes
# in AUDIO_FILES.md. Run from anywhere:  powershell -ExecutionPolicy Bypass -File get_audio.ps1
$ErrorActionPreference = 'Stop'
$proj = Join-Path $PSScriptRoot '..\uw_speech_enhancement' | Resolve-Path
Set-Location $proj
& "$env:USERPROFILE\anaconda3\shell\condabin\conda-hook.ps1"
conda activate uwse

$expected = @{
  'tone_1k.wav' = '7504aa722350dbe89fd08fd4cb049276d1b38aec564fc15a92552c5d651c99b4'
  'sweeps.wav'  = '8f677f99c24e599abeeb2402d18ac5d858942898989048249996fdbe6cbfda0b'
  'pilot.wav'   = 'a9d7fdacabbb727aecdf42a15054f639df7328729da9276bd053261ae7a9e29a'
  'speech.wav'  = '713aab642571db29af2ac4f31d671519b236d80dddf37311d3a067d4bd92bdc0'
  'anchor.wav'  = '5b0a52684b6173d81737ad281547cdcded9965b23048cbc5043f15ffb843e58e'
  'bubble.wav'  = '412c06981a9f2af52d44fc94ff5bce9c995922e938b0fd193cda65368c736a19'
}
$session = 'data\bench\v1\session'

if (-not (Test-Path "$session\speech.wav")) {
  'Building data/bench/v1 (a few minutes, CPU) ...'
  python scripts/make_playlists.py --plan pool --librispeech-root data/librispeech --out data/bench/v1
  if ($LASTEXITCODE -ne 0) { throw 'make_playlists.py failed' }
  python scripts/make_session_audio.py --bench data/bench/v1
  if ($LASTEXITCODE -ne 0) { throw 'make_session_audio.py failed' }
}

$bad = 0
foreach ($f in $expected.Keys | Sort-Object) {
  $p = Join-Path $session $f
  if (-not (Test-Path $p)) { "MISSING  $f"; $bad++; continue }
  $h = (Get-FileHash $p -Algorithm SHA256).Hash.ToLower()
  if ($h -eq $expected[$f]) { "OK       $f" } else { "MISMATCH $f  $h"; $bad++ }
}
if ($bad) { "$bad file(s) wrong: do not record with this audio."; exit 1 }
"All six files match. Audio is in $proj\$session"
