# EDL-PFIN ileri araştırma raporu · Aşama 6–9

**Karar özeti.** Aynı checkpoint ile 10.000 yeni test jetinde, A/B’nin diğer parçacıklarla ilişkilerini kapatmak top skorunu **12,96 yüzde puan düşürdü**. Tek AB kenarını kapatmak skoru **0,19 puan artırdı**. Önceden sabitlenen dört yön, E2’de kaybedilen 866 nominal top kabulünün **849’unu (%98,04)** geri getirdi. QCD yanlış kabulü aynı eşikte %5,42’den %6,40’a çıktı. Eşlenmiş top jetlerinde daha geniş AB açısı hem daha büyük komşuluk kaybıyla hem daha güçlü geri yüklemeyle ilişkiliydi. Bu ilişki, bir fiziksel büyüklüğü tek bir temsil doğrultusuna atamak için gereken önceden belirlenmiş eşiği geçmedi. [Sağlamlık](results/ileri/stage7/verification.json), [Fiziksel eşleme](results/ileri/stage8/matched_effects.csv), [Temsil müdahalesi koşulu](results/ileri/stage8/activation_patch_gate.json)

## 1. Aşamaların durumu

| Aşama | Durum | Denetim |
|---|---|---|
| 6 · Bağımsız denetim | Geçti | Pilot ve Aşama 4’ten 64’er jette özgün ileri geçiş, açık P maskesi, sabit normalizasyon ve tam geri yükleme eşleşti. Aşama 4’ün 384.000 kaydı, eşli aralıkları, AUC’si ve karar geçişleri yeniden hesaplandı. [Denetim](results/ileri/stage6/audit.json) |
| 7 · Sağlamlık | Geçti | 5.000 top ve 5.000 QCD jeti, 42 koşul, 420.000 doğrulanmış kayıt. Müdahalesiz ve tam geri yükleme çıktıları birebir eşleşti. 7.351 jette padding kontrolü geçti. [Koşu](results/ileri/stage7/run.json), [Doğrulama](results/ileri/stage7/verification.json) |
| 8 · Fiziksel yorum | Tamamlandı | Aynı tertiller ve eşleme ayrı kalibrasyon ve analizde uygulandı. 16 karşılaştırmanın 6’sı denge ölçütünü geçti. Ek temsil değiş tokuşu, önceden belirlenen etki büyüklüğü sağlanmadığı için uygulanmadı. [Fiziksel doğrulama](results/ileri/stage8/verification.json) |
| 9 · Karar teslimi | Tamamlandı | Üç örneklem karşılaştırması, beş sunum grafiği ve sonuçtan bağımsız seçilen örnek jetin sayısal izi hazır. [İlerleme ve kontroller](results/ileri/ILERLEME.md) |

Kalibrasyon kodu sadece 4.000 eski kalibrasyon jetinde yeniden yürütüldü. Eşik **0,6035174131**, dört yönün projektör farkı ise **0** olarak yeniden elde edildi. Aşama 4’ün saklı Φ ve ΦI2 vektörlerinden F ileri geçişi yeniden kuruldu ve **1.060/1.089** top geri kazanımı doğrulandı. Pilot E1 ortalamasının ham değeri +0,605024 puandır. Önceki metinde gösterilen +0,60 değeri iki ondalıklı doğru yuvarlamayla **+0,61** olur. Ölçüm dosyaları ve önceki raporlar korundu. [Latent yeniden oynatma](results/ileri/stage6/stage4_projection_replay.json), [Yuvarlama kaydı](results/ileri/stage6/report_correction.json)

Makale şekillerinin tarihsel üretim zinciri açık kaldı. Sabit commit’in notebook’u nominal EDL TopData modelini ve açık maske akışını işaret ediyor. Açık akış P’ye karşılık geliyor. Şekil 16 ve 18’i bu çalıştırmanın checkpoint baytlarına ve örnek satırlarına bağlayan kayıt bulunamadı. Sunumda makalelerin bildirdiği düşüş ile bu çalışmada ölçülen E1 ve P sonuçları kaynakları belirtilerek ayrı gösterilebilir. [Notebook kanıtı](results/ileri/stage6/historical_evidence.json), [2025 Şekil 16](https://arxiv.org/html/2501.05656v1#S6), [2023 Şekil 18](https://doi.org/10.1088/2632-2153/ace0a1)

## 2. Bağımsız örneklemde ne değişti?

Resmî v0 TopData test dosyasından 16 küçük pencere alındı. Seçilen 10.000 jetin önceki 5.500 pilot ve 22.000 Aşama 4 aday jetiyle satır kimliği ve 60 slotluk girdi SHA256 kesişimi sıfır. Beş aday girdi kopyası seçimden önce dışlandı. Aynı model, aynı pT sıralı 60 slot ve sabit eşik kullanıldı. [Örneklem ve hash](results/ileri/stage7/sample_identity.json), [İndeks](results/ileri/stage7/sample_index.csv)

Ortalama Δp(top), aynı jetin B0 skoruna göre **yüzde puandır**. Köşeli parantezler 2.000 tekrarlı eşli bootstrap %95 güven aralığıdır. [Sınıf ölçümleri](results/ileri/stage7/class_effects.csv), [Eşli karşıtlıklar](results/ileri/stage7/paired_contrasts.csv)

| Müdahale | Pilot Top, n=500 | Aşama 4 Top, n=6.000 | Yeni Top, n=5.000 | Yeni QCD, n=5.000 |
|---|---:|---:|---:|---:|
| E1 · AB kenarı | +0,61 | +0,20 | +0,19 [+0,09; +0,30] | +0,40 [+0,29; +0,50] |
| E2 · AB dışındaki A/B kenarları | −13,88 | −13,38 | −12,96 [−13,48; −12,46] | −1,04 [−1,37; −0,68] |
| E3 · Tüm A/B kenarları | −13,42 | −13,10 | −12,47 [−13,02; −11,94] | −0,58 [−0,92; −0,23] |
| P · E3 ve uç ΦI2 | −15,84 | −15,39 | −14,77 [−15,34; −14,22] | −1,68 [−2,00; −1,33] |
| D · Doğrudan Φ | −9,95 | −10,48 | −10,45 [−10,85; −10,06] | +0,58 [+0,31; +0,84] |

- **H1 desteklenmedi, H2 desteklendi.** Top jetlerinde E2−E1 farkı **−13,16** puan oldu (eşzamanlı %95 GA −13,83 ile −12,49). E3, eşit sayıda rastgele kenardan **−12,00** ve rastgele iki uçlu komşuluktan **−12,91** puan daha aşağıdaydı. Rastgele kenar kontrolleri üç seed ile tekrarlandı. E1 bazı jetlerde skoru düşürebilir. Bulgular ortalama baskınlık sorusunu yanıtlıyor. [Birincil karşıtlıklar](results/ileri/stage7/paired_contrasts.csv)
- **H3’ün iki bileşeni desteklendi.** P−E3 **−2,30** (eşzamanlı %95 GA −2,39 ile −2,20), D−B0 **−10,45** puandı (−10,97 ile −9,92). P’ye nominal uç ΦI2’yi geri eklemek **+11,07**, yalnız kenarları geri eklemek **+9,46** puan getirdi. E3’e AB dışındaki kenarları geri eklemek **+12,67** puan verdi. Bu karşıtlıklar farklı müdahale durumlarından başlar. [Geri yüklemeler](results/ileri/stage7/paired_contrasts.csv)
- **İç mekanizma.** Top jetlerinde E2 ortalama latent L2 farkı **13,67** idi ve doğrudan Φ değişmedi. Ortalama Δe(top) **−14,68**, Δe(QCD) **+0,41**, Δu **+0,153** oldu. EDL oranının jet bazında cebirsel ayrımında Δp(top)’un **−10,31** puanı top kanıtı, **−2,66** puanı QCD kanıtı teriminden geldi. QCD jetlerinde E2’nin latent L2 farkı 12,05, ortalama Δe(QCD) −43,58 ve Δu −0,016 idi. Yaklaşık 0,98380 nominal AUC yardımcı ölçümdür. [Kanıt ve latent ölçümleri](results/ileri/stage7/class_effects.csv), [AUC](results/ileri/stage7/auc.csv)

## 3. Dört yön, rastgele kontroller ve karar

Sabit dört yön, E2’de top jetlerinin kayıp etkileşim temsilinin kare L2 büyüklüğünün **%89,02**’sini yakaladı. Aşama 4’te bu oran %89,25 idi. Yeni QCD jetlerinde oran **%59,47**. Aşağıdaki artışlar E2’ye göredir. Dört rastgele seed önce aynı jet içinde ortalandı. [Yönler](results/ileri/stage7/direction_capture.csv), [Kontrol seed’leri](results/ileri/stage7/random_seed_groups.json)

| E2’den geri yükleme | Top Δp(top), yüzde puan | E2’nin düşürdüğü 866 top kabulünden dönen |
|---|---:|---:|
| Tam etkileşim toplamı | +12,96 | 866 |
| Dört sabit yön | +13,31 [%95 GA +12,78; +13,86] | 849 |
| Dik tümleyen | −1,84 | 37 |
| Rastgele 4B, doğal izdüşüm | +3,52 | Her seed ayrı kaydedildi |
| Rastgele 4B, aynı norm | +5,76 | 116–747 |
| Rastgele dik yön, aynı norm | −5,30 | 95–109 |

Dört yönün eşit normlu rastgele 4B ortalamasına farkı **+7,55** puan (eşzamanlı %95 GA +7,12 ile +7,99), rastgele dik yöne farkı **+18,61** puan (+17,79 ile +19,42). Rastgele 4B sonuçları değişkendi. Seed 202’nin ortalama top skor artışı **+13,37** puan, geri dönen kabul sayısı **747** ve QCD yanlış kabulü **%8,56** idi. Sabit uzayın avantajı ortalama kontrol ve kabul geri kazanımıyla ölçüldü. Altuzayın benzersizliği açık kaldı. [Seed başına skor ve karar](results/ileri/stage7/class_effects.csv), [Eşik ölçümleri](results/ileri/stage7/threshold.csv)

Sabit eşikte B0 top seçimi **%92,04**, E2 **%75,88**, dört yön geri geldiğinde **%92,44**. Aynı üç QCD yanlış kabul oranı **%5,42 → %4,96 → %6,40**. Dört yönün B0’a göre +0,98 QCD yüzde puan artışının %95 GA’sı +0,68 ile +1,32. Geri yükleme, aynı jetin nominal iç temsilini kullanan bir model denetimidir. [Karar geçişleri](results/ileri/stage7/threshold.csv)

## 4. Fiziksel anlam ve sınır

Fiziksel büyüklükler ham dört-momentumlardan yeniden hesaplandı. Jet kütlesi, pT ve geçerli parçacık sayısı hem ilk 60 hem tam 200 slot için, A/B pT payları da her iki skaler toplamla ayrı kaydedildi. Çift ΔR hesabında azimut periyodik sarıldı. Ana müdahaleler ilk iki geçerli pT slotuna uygulandı. Enerjiye göre çift seçimi 678 top ve 215 QCD jetinde değişti. Bu top alt grubunda enerjiyle seçilen çiftin E2 etkisi pT seçimine göre **−1,45** puan daha büyüktü [%95 GA −2,81; −0,13]. [Ham fizik ölçümleri](results/ileri/stage7/jets.csv), [Enerji tanısı](results/ileri/stage7/paired_contrasts.csv)

Top jetlerinde E2 kaybı, düşük/yüksek AB kT tertilinde **−10,28/−15,66**, dört yön kurtarması **+10,14/+16,58** puandı (n=1.332/2.472). Orta ve üst jet kütlesi tertilinde E2 etkisi **−20,13/−8,13** puandı (n=2.019/2.973). En düşük kütle diliminde yalnızca sekiz top jeti vardı. QCD’de orta ve üst kütle tertilinde E2 etkisi **−8,57/+9,58** puan oldu (n=1.242/536). [Tertiller ve aralıklar](results/ileri/stage8/tertile_effects.csv)

Kütle, jet pT, parçacık sayısı ve A/B pT payları dengelenince de Top ΔR ilişkisi görüldü. Aşağıda fark, üst eksi alt **kalibrasyon ΔR tertili** ve eşlenmiş jet çifti (‘pair match’) üzerindedir. [Denge ve ortak destek](results/ileri/stage8/matching_balance.csv), [Eşli aralıklar](results/ileri/stage8/matched_effects.csv)

| Örnek | Eşlenmiş çift | En büyük mutlak SMD | E2 etkisi farkı, puan [%95 GA] | Dört yön kurtarması farkı, puan [%95 GA] |
|---|---:|---:|---:|---:|
| Top kalibrasyon | 512 | 0,067 | −7,05 [−8,89; −5,21] | +7,73 [+5,75; +9,65] |
| Top bağımsız test | 1.244 | 0,096 | −7,56 [−8,84; −6,34] | +8,61 [+7,33; +9,97] |
| QCD bağımsız test | 631 | 0,085 | −6,22 [−7,77; −4,73] | +7,96 [+6,28; +9,69] |

Top testinde üst ΔR tertilinin %47,6’sı eşlenebildi. QCD kalibrasyon ΔR dengesi sınırı aştı (SMD 0,171), dolayısıyla QCD için iki örneklemde dengeli tekrar gösterilemedi. kT ve AB kütlesinin Top eşlemeleri testte yeterli, kalibrasyonda sınırın biraz üzerindeydi. AB momentum paylaşımı z için A/B paylarıyla birlikte ortak destek zayıftı. Sürekli düzeltmede Top E2 etkisi, bir kalibrasyon IQR’si daha yüksek ΔR ile **−5,31 puan** değişti (HC3 %95 GA −5,92 ile −4,71). Kalibrasyon katsayısı −5,23 puandı. [Koşullu katsayılar](results/ileri/stage8/conditional_HC3.csv)

ΔR’nin koşullu ilişkisi top jetlerinde eksen 1 ve 4’te pozitif, eksen 3’te negatif olarak iki örneklemde tekrarlandı. Eksen 2’nin kalibrasyon aralığı sıfırı içerdi. Eşlenen Top ΔR gruplarının eksen-1 farkları **+2,18** [1,75; 2,61] ve **+2,62** [2,35; 2,87] temsil birimiydi. Önceden belirlenmiş **4,40 birim** eşiği her iki örneklemde de sağlanmadı. Bu yüzden eşlenmiş jetler arasında eksen-1 değiş tokuşu uygulanmadı. ΔR, kT ve çift kütlesi ilişkili ölçülerdir. Gözlenen örüntü, mekanizmanın duyarlı olabileceği bir fiziksel bölgeyi tanımlar. Tek bir değişkenin veya tek bir nöronun nedensel kimliği açık. [Eksen karşıtlıkları](results/ileri/stage8/matched_effects.csv), [Önceden belirlenen geçiş koşulu](results/ileri/stage8/activation_patch_gate.json)

## 5. Salı sunumu ve karar seçenekleri

**Savunulabilir.** Üç ayrı örneklemde komşuluk koşulları tek AB kenarına göre daha büyük ortalama top skor kaybı üretti. Uç ΦI2 ve doğrudan Φ etkileri ayrılabildi. Sabit dört yön, norm eşit rastgele kontrollerin ortalamasını aştı ve top kabulünü geri taşıdı. QCD yanlış kabulündeki artış bu bulgunun bir parçası. Eşlenmiş Top ΔR ilişkisi, belirlenen beş karıştırıcı ölçütte denge sağlanan alt grupta tekrarlandı.

**Açık kalan iddialar.** Tarihsel şekil üretiminin birebir eşliği, dört yönün tek tek fiziksel karşılıkları ve farklı checkpoint ya da gerçek veri için genellenebilirlik ayrı kanıt gerektirir. Geri yükleme sonucu, modelin kendi nominal aktivasyonlarına erişen bir deneyden gelir.

**Gösterim için jet 315720.** Kalibrasyon fizik medyanlarına yakınlığıyla, skorlar görülmeden seçildi. Jet kütlesi 156,87 GeV, pT 593,94 GeV, N=51 ve AB ΔR=0,109. A/B’nin skaler pT payları %22,57 ve %13,84. Bu jette tüm gösterilen koşullar sabit eşiğin üstünde kaldı. Örnek, kabulü değişen jetlerin yerine toplu istatistiği destekleyen bir hesap izi sunar. [Sayısal iz](results/ileri/stage7/representative_jet.json)

| İşlem | Kapalı geçerli kenar | AB ΦI normu | B0’a göre latent L2 | e(top) / e(QCD) | p(top) | u |
|---|---:|---:|---:|---:|---:|---:|
| B0 | 0 | 25,74 | 0,00 | 26,17 / 0 | %96,45 | 0,071 |
| E1 | 1 | 0,00 | 1,16 | 30,89 / 0 | %96,96 | 0,061 |
| E2 | 98 | 25,74 | 10,03 | 7,87 / 0 | %89,86 | 0,203 |
| E2 + dört yön | 98 | 25,74 | 3,40 | 26,69 / 0 | %96,51 | 0,070 |

Sunum grafikleri: [Müdahaleler ve kontroller](results/ileri/stage9/01_mudahale_ve_kontrol.png), [Temsil ve karar eşiği](results/ileri/stage9/02_temsil_ve_karar.png), [Üç örneklemin karşılaştırması](results/ileri/stage9/03_orneklemler_arasi.png), [Fiziksel tertiller](results/ileri/stage9/04_fizik_tertil.png), [Eşlenmiş fiziksel farklar](results/ileri/stage9/05_fizik_esleme.png).

**Karar size ait.** Mevcut kanıtla çalışma, model içi komşuluk mekanizması ve sınıfa göre etkileri üzerine tamamlanabilir. Fiziksel yorumu derinleştirmek isterseniz, ΔR ile birlikte değişen kT ve çift kütlesini güçlü ortak destek altında ayırmaya odaklanılabilir. Alternatif olarak dört yönün karar davranışına etkisi, özellikle QCD yanlış kabulü ve rastgele altuzaylar arasındaki değişkenlik üzerinden incelenebilir. Bu iki yön farklı bilimsel soruları yanıtlıyor. Mevcut kanıt belirli bir fiziksel açıklamayı otomatik seçmek için yeterli değil.

## Tekrar üretilebilirlik

Özgün commit `2796c575b207b34d5833ee24e69011e6660132ba` ve checkpoint SHA256 `91988408da67f9218417e5bf42ac32991b610538dc010670df7f429cd57430b8`. Kaynak Zenodo TopData v0, DOI `10.5281/zenodo.2603256`. Yeni indirmede **29.884.416 bayt** aralık okundu. Ana CPU koşusu iki iş parçacığıyla **234,88 saniye** sürdü ve **670 MiB** tepe çalışma kümesine ulaştı. Plan, eski raporlar ve ham kayıtlar korunuyor. [Plan](results/ileri/PLAN.md), [Plan hash ve zaman damgası](results/ileri/plan_lock.json), [İndirme hash’leri](results/ileri/stage7/ranges.json), [Koşu ölçümleri](results/ileri/stage7/timing.csv), [Önceki dosya hash’leri](results/ileri/stage6/preserved_files.json), [Ham skorlar](results/ileri/stage7/per_jet.csv.gz), [Latent tensörler](results/ileri/stage7/latent.h5.xz).

Proje kökünde mevcut CPU sanal ortamıyla:

```powershell
$env:PYTHONUTF8 = '1'
$env:OPENBLAS_NUM_THREADS = '2'
$env:OMP_NUM_THREADS = '2'
$env:MPLCONFIGDIR = (Resolve-Path cache).Path
$pfin = '.\.venv\Scripts\python.exe'

& $pfin -B -u src/ileri_audit.py
& $pfin -B -u src/ileri_replay.py
& $pfin -B -u src/ileri_data.py fetch
& $pfin -B -u src/ileri_data.py prepare
& $pfin -B -u src/ileri_run.py
& $pfin -B -u src/ileri_stats.py
& $pfin -B -u src/ileri_physics.py
& $pfin -B -u src/ileri_figures.py
```

`fetch`, yerel ham pencereyi yeniden almak gerektiğinde kullanılır ve mevcut aralık önbelleğinden okur. İlk beş aşamanın anlatımı ayrı raporlardadır. [Pilot](PFIN_PILOT_RAPORU.md), [Toplu rapor](PFIN_ARASTIRMA_TOPLU_RAPORU.md)

