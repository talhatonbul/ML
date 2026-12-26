# EDL-PFIN araştırma arşivi

Bu arşiv, aynı eğitilmiş EDL-PFIN modelinde tek AB kenarının, A/B komşuluğunun, etkileşim uçlarının ve doğrudan parçacık dalının etkisini ayıran 1–9. aşamaların dosyalarını içerir.

| Dosya veya klasör | İçerik |
|---|---|
| [PFIN_PILOT_RAPORU.md](PFIN_PILOT_RAPORU.md) | Pilot ve 1–3. aşamaların doğrulaması |
| [PFIN_ARASTIRMA_TOPLU_RAPORU.md](PFIN_ARASTIRMA_TOPLU_RAPORU.md) | 1–5. aşamalar ve 12.000 jetlik kontrollü deney |
| [PFIN_ILERI_ARASTIRMA_RAPORU.md](PFIN_ILERI_ARASTIRMA_RAPORU.md) | 6–9. aşamalar, 10.000 ayrı jetlik test ve fizik analizi |
| [src/](src/) | Özgün proje kodu, örnekleme, değerlendirme, istatistik, grafik ve denetim betikleri |
| [results/](results/) | Jet düzeyindeki ölçümler, özet tablolar, tensör örnekleri, planlar ve grafikler |
| [logs/](logs/), [source_metadata/](source_metadata/), [config/](config/) | Kaynak kayıtları, sürümler, doğrulama logları ve sabit model konfigürasyonu |
| [archive_manifest.json](archive_manifest.json) | Dosya yolları, boyutları, SHA256 kayıtları, sabit kaynak URL’leri ve yeniden üretilecek girdi dosyaları |
| [repro/restore_archive.py](repro/restore_archive.py) | Kayıpsız açma, hash doğrulama ve sabit üçüncü taraf kaynaklarını edinme |

GitHub’da görüntülenen üç raporun bağlantıları arşive göre ayarlanmıştır. Raporların ve önceki README’nin özgün baytları [repro/original_markdown/](repro/original_markdown/) içinde saklanır. Araştırma çıktıları bu arşiv için yeniden hesaplanmamıştır.

<a id="buyuk-ciktilar"></a>

## Büyük çıktılar

Dört büyük bilimsel çıktı kayıpsız sıkıştırıldı. Açma betiği byte dizilerini yeniden birleştirir ve özgün SHA256 değerlerini kontrol eder.

| Özgün çıktı | Arşiv dosyası |
|---|---|
| `results/stage4/per_jet.csv` | [Gzip](results/stage4/per_jet.csv.gz) |
| `results/stage4/representations.h5` | [XZ parça 01](results/stage4/representations.h5.xz.part01), [XZ parça 02](results/stage4/representations.h5.xz.part02) |
| `results/ileri/stage7/per_jet.csv` | [Gzip](results/ileri/stage7/per_jet.csv.gz) |
| `results/ileri/stage7/latent.h5` | [XZ](results/ileri/stage7/latent.h5.xz) |

CPython ile arşiv kökünde ağ erişimi olmadan doğrulama veya yeni, ayrı bir klasöre açma:

```powershell
python -B repro/restore_archive.py verify
python -B repro/restore_archive.py restore ..\PFIN_Yeniden
python -B repro/restore_archive.py fetch-sources ..\PFIN_Yeniden
```

Son satır, özgün FAIR4HEP kodunu ve 395.479 baytlık checkpoint’i sabit commit’ten indirir. Kaynaklar SHA256 ve Git blob kimliğiyle kontrol edilir. Araştırma kodu bu dosyaları yürütme klasöründe bekler. [FAIR4HEP sabit commit](https://github.com/FAIR4HEP/PFIN4UQAD/tree/2796c575b207b34d5833ee24e69011e6660132ba)

<a id="girdi-verileri"></a>

## Arşiv dışında bırakılan girdiler

Tam test dosyası, aralık önbellekleri, sanal ortam, pip/çizim önbellekleri, geçici dosyalar ve sağlayıcının oturum sayfası arşive eklenmedi. Üçüncü taraf kaynak kodu ve checkpoint tekrar kopyalanmak yerine sabit sürümden edinilir. Aşağıdaki ham ve işlenmiş veri kesitleri, resmî test dosyasından yeniden oluşturulabilir. Dosya boyutları ve özgün hash’ler manifestte yer alır. [Zenodo TopData v0](https://zenodo.org/records/2603256), [Kaynak ve çıkarma manifesti](archive_manifest.json)

| Veri kopyası | Yeniden elde etme |
|---|---|
| `data/test_pilot_raw.parquet` | `src/fetch_data.py hdf5 --rows-per-window 1100` |
| `data/test_pilot_processed.h5` | Özgün `core.prepare_data()` |
| `results/stage4/reference_windows.parquet` | `stage4_data.fetch()` |
| `results/stage4/model_inputs.parquet` ve `processed_inputs.h5` | `stage4_data.prepare(stage4_data.ANALYSIS_PER_CLASS)` |
| `results/ileri/stage7/reference_windows.parquet` | `src/ileri_data.py fetch` |
| `results/ileri/stage7/model_inputs.parquet` ve `processed_inputs.h5` | `src/ileri_data.py prepare` |

## Yeniden çalıştırma

Aşağıdaki komutlar yeni yürütme klasörü içindir. Araştırmanın ölçülen ortamı Windows, CPython 3.13.17 ve PyTorch 2.16.0+cpu idi. [Paket sürümleri](logs/environment-freeze.txt)

```powershell
Set-Location ..\PFIN_Yeniden
python -m venv .venv
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
$env:TEMP = (Resolve-Path tmp).Path
$env:TMP = $env:TEMP
$env:PIP_CACHE_DIR = (Resolve-Path cache).Path
$env:MPLCONFIGDIR = (Resolve-Path cache).Path
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$pfin = '.\.venv\Scripts\python.exe'
& $pfin -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
Get-Content logs/environment-freeze.txt | Where-Object { $_ -notmatch '^torch==' } | Set-Content -Encoding utf8 tmp/requirements-nontorch.txt
& $pfin -m pip install -r tmp/requirements-nontorch.txt
& $pfin -m pip check
```

Test girdilerini yeniden kurmak için aşağıdaki komutları kullanın. İndirme betikleri yalnızca belirlenen test dosyası aralıklarını ister. Yeniden üretilen dosyalar ve çalışma logları bu yeni klasöre yazılır.

```powershell
& $pfin -B -u src/fetch_data.py hdf5 --rows-per-window 1100
& $pfin -B -c "import sys; sys.path.insert(0,'src'); from core import prepare_data; prepare_data()"
& $pfin -B -c "import sys; sys.path.insert(0,'src'); import stage4_data as s; s.fetch(); s.prepare(s.ANALYSIS_PER_CLASS)"
& $pfin -B -u src/ileri_data.py fetch
& $pfin -B -u src/ileri_data.py prepare
```

- Pilot koşuları `src/run_pilot.py` için `smoke`, `small`, `pilot` ve `baseline` sırasını, ardından `src/summarize.py` betiğini kullanır. [Pilot çalıştırma bilgisi](repro/original_markdown/README.md.gz)
- 4. aşama için `src/stage4_run.py` ile `calibrate`, `smoke` ve `analyze`, ardından `src/stage4_stats.py`, `src/stage4_figures.py` ve `src/stage4_verify.py` çalıştırılır. [Plan](results/stage4/PLAN.md)
- 6. aşamada `src/ileri_audit.py` ve `src/ileri_replay.py` özgün kanıt dosyalarını denetler. Ardından `ileri_run.py`, `ileri_stats.py`, `ileri_physics.py` ve `ileri_figures.py` ile 7–9. aşamalar çalıştırılır. [Plan](results/ileri/PLAN.md), [Özgün denetim](results/ileri/stage6/audit.json)

Özgün denetim betikleri tarihsel dosya hash’lerini de kontrol eder. Sonuçlar yeniden üretilince zamanlama logları ve çalıştırma kayıtları farklı olabilir. Tarihsel hash denetimini, açılmış özgün ölçümleri yeniden hesaplama için değiştirmeden önce yapın. Özgün aralık önbelleği geri yüklenecekse kayıtlı bayt aralıkları ve SHA256 manifestleri kullanılabilir. [Pilot aralıkları](logs/hdf5_ranges.json), [Aşama 4 aralıkları](results/stage4/data_ranges.json), [Aşama 7 aralıkları](results/ileri/stage7/ranges.json)

[EDL-PFIN makalesi](https://arxiv.org/abs/2501.05656), [önceki PFIN çalışması](https://arxiv.org/abs/2210.04371), [mekanistik yorumlanabilirlik çalışması](https://arxiv.org/abs/2605.09881)

