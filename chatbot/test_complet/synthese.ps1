
Add-Type -AssemblyName System.Speech
$taches = Get-Content -Raw -Encoding UTF8 $args[0] | ConvertFrom-Json
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice("Microsoft Hortense Desktop")
$format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo 16000, ([System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen), ([System.Speech.AudioFormat.AudioChannel]::Mono)
foreach ($t in $taches) { $s.Rate = $t.debit; $s.SetOutputToWaveFile($t.fichier, $format); $s.Speak($t.texte) }
$s.SetOutputToNull()
