# EDL-PFIN uygulanabilirlik pilotu

## 1. Nihai karar · UYGULANABİLİR

Özgün EDL-PFIN checkpoint’i yerel CPU’da çalıştı. Aynı 1.000 test jetinde AB kenarı, A/B komşuluğu, etkileşim dalının uç çıktıları ve doğrudan parçacık dalı ayrı ayrı müdahaleye açıldı. Maskesiz ayrıştırma, açık değerlendirme koduyla karşılaştırma, kenar sayımı ve tam geri yükleme kontrolleri geçti. Pilotun tüm koşulları ve kontrolleri 30,6 saniyede çalıştı. Bu düzenek, sabit modelde araştırma sorusunu daha geniş bir test örnekleminde sınamaya elverişli.

## 2. Aşama kontrol tablosu

| Aşama | Başarı ölçütü | Durum | Kanıt |
|---|---|---|---|
| 1 | Özgün ağırlıkların eksiksiz yüklenmesi | GEÇTİ | 26/26 tensör, 96.806 parametre, geçerli blob ve boyut. [Model kaydı](results/metrics_pilot.json) |
| 1 | Referans test verisi ve CPU tahmini | GEÇTİ | 8 → 300 → 1.000 jet ve ayrı 3.000 jet. [Örnek kimlikleri](results/sample_index.csv) |
| 1 | Sonlu ve tutarlı EDL çıktıları | GEÇTİ | Tüm e, p ve u kontrolleri başarılı. [Test kaydı](results/verification.json) |
| 1 | Referansla makul nominal uyum | GEÇTİ | 3.000 jette AUC 0,98505. Referans %95 GA içinde. [AUC](results/auc_summary.csv) |
| 1 | Kaynak ve performansın tekrarlanabilirliği | GEÇTİ | [Kaynak ve hash kaydı](logs/provenance.json), [komutlar](README.md), [zaman ve RAM](results/runtime_summary.csv) |
| 2 | Parçacık, kenar ve latent tensörlerine erişim | GEÇTİ | [Şekiller ve değerler](results/tensor_shapes.json), [iki jetin tensörleri](results/tensor_examples.npz) |
| 2 | Ayrıştırılmış ve özgün ileri geçiş eşliği | GEÇTİ | 1.000 jette e, p, u için maksimum mutlak fark 0. [Eşlik kaydı](results/metrics_pilot.json) |
| 2 | Kenar ve uç maskesi farkının doğrulanması | GEÇTİ | E1’de 1, P’de 2N−3 geçerli kenar ve iki ΦI2 uç çıktısı kapatıldı. [Jet başına sayımlar](results/pilot_per_jet.csv) |
| 2 | İki dalın bağımsız kontrolü | GEÇTİ | P’de doğrudan Φ korundu. D’de yalnızca iki Φ çıktısı değişti. [Test](logs/verification.log) |
| 3 | Ayrı müdahaleler, sayımlar ve değişmezlik | GEÇTİ | 19 koşul, 19.000 kayıt. Padding kenarı bulunan 727 jette sıfır etki. [Test](results/verification.json) |
| 3 | Tam geri yükleme | GEÇTİ | E1 ve P tam geri yüklemelerinde e, p, u farkı 0. [Eşlik kaydı](results/metrics_pilot.json) |
| 3 | Sınıf bazında etkiler ve rastgele kontroller | GEÇTİ | Sınıf başına 500 jet ve 2.000 eşli bootstrap tekrarı. [Özet](results/pilot_class_summary.csv), [farklar](results/pilot_paired_contrasts.csv) |
| 3 | E1, E2, E3 ve P’nin ağda karşılığı | GEÇTİ | Kenar, komşuluk ve ΦI2 uç çıktıları ayrı ölçüldü. [Tensör örnekleri](results/tensor_examples.npz) |
| 3 | Daha geniş çalışmanın maliyeti ve yapılabilirliği | GEÇTİ | Tüm pilot akışı 30,6 ms/jet, tepe RAM 724 MiB. [Ölçümler](results/runtime_summary.csv) |

## 3. Orijinal model eşliği

Checkpoint `2796c575b207b34d5833ee24e69011e6660132ba` commit’inden alındı. Boyut 395.479 bayt ve blob `f1edee53c9915e3c2d58f1060c2659c43c0b8d7f` doğrulandı. 60 slotlu, 64 boyutlu model `weights_only=True`, `strict=True`, `eval()` ve `inference_mode()` ile çalıştı. Sınıf 0 QCD, sınıf 1 top. `u=2/S`, EDL belirsizlik kütlesidir. [Sabit kaynak](https://github.com/FAIR4HEP/PFIN4UQAD/tree/2796c575b207b34d5833ee24e69011e6660132ba)

Resmî v0 `test.h5` dosyasının beş penceresinden 5.500 simülasyon jeti okundu. Kullanılan 10.207.904 baytın tamamı DESY kopyasındaki karşılıklarıyla eşleşti. Alternatif Parquet kopyasıyla ilk 128 satırın ilk iki dört-momentumu, etiketi ve `ttv` değeri eşleşti. Özgün ön işleme ilk 60 slotu kendi sırasıyla alıyor. Havuzda 5.500 jet pT, 78 jet enerji sırasındaydı. Pilot içinde enerjiye göre tanımlanan uç çifti 74 jette değişti. Enerji kontrolü, model girdisini sabit tutarak 60 slot içinden yeni uçları seçti. [Zenodo](https://zenodo.org/records/2603256), [DESY eşliği](logs/desy_range_comparison.json), [Parquet kontrolü](logs/parquet_metadata.json)

AUC 300 jette **0,98333** [%95 GA 0,97009–0,99329], 1.000 jette **0,98384** [0,97738–0,98944], ayrı 3.000 jette **0,98505** [0,98167–0,98825]. Son ölçüm notebook’taki **0,983832** değerinden +0,001215 yüksek. Ölçüm iki CPU iş parçacığı ve 16 jetlik batch ile yapıldı. 3.000 jetin nominal ileri geçişi 4,78 s duvar süresi, 9,56 s işlemci süresi ve 449 MiB tepe RAM kullandı. Ayrıştırma toleransları e için mutlak 10⁻⁴ ve bağıl 10⁻⁵, p ve u için mutlak 10⁻⁵ idi. [Notebook](https://github.com/FAIR4HEP/PFIN4UQAD/blob/2796c575b207b34d5833ee24e69011e6660132ba/evaluation/PFIN-Explorer.ipynb), [ROC](results/nominal_roc.png)

## 4. Pilot sonuçları

**Kaynak kod tespiti.** `EvalTools.py` 719–724. satırlarda Φ ve çift öznitelikleri önce hesaplanıyor. `masked_track` çift kimliği olarak döndürülüyor. Etkileşim dalındaki maskeyi `m[:, :, mask_index] = 0` değiştiriyor. 562–587. satırlar iki uca bağlı kenarları ve iki uçtaki ΦI2 çıktılarını kapatıyor. Ağ, komşuluk toplamını özgün parçacık sayısına bölüyor ve ΦI2’ye bu özetle birlikte parçacık özelliklerini veriyor.

**Deney.** P, açık kodun CPU çıktısını 1.000 jetin tamamında birebir verdi. E3’te A/B komşuluk özeti sıfır olurken ΦI2, A/B’nin kendi parçacık girdisiyle çalışmaya devam etti. P bu iki ΦI2 çıktısını da kapattı. Pilotun ortalama etkileri aşağıda. Δp(top), her koşulun aynı jetteki B0 değerine göre farkı ve yüzde puan cinsindendir. B0 ortalama p(top) top için %86,88, QCD için %10,05 idi.

| Koşul | İşlem | Top Δp(top) | QCD Δp(top) |
|---|---|---:|---:|
| B0 | Nominal | 0,00 | 0,00 |
| E1 | AB kenarını kapat | +0,60 | +0,24 |
| E2 | AB’yi tut, diğer A/B kenarlarını kapat | −13,88 | −0,99 |
| E3 | Tüm A/B kenarlarını kapat | −13,42 | −0,57 |
| P | E3 ve iki uç ΦI2 çıktısını kapat | −15,84 | −1,61 |
| D | Yalnızca iki doğrudan Φ çıktısını kapat | −9,95 | +1,53 |
| R | E3’e yalnızca AB’yi geri yükle | −13,88 | −0,99 |
| R | P’ye nominal uç ΦI2 çıktılarını geri yükle | −3,79 | −1,90 |
| R | P’yi tam geri yükle | 0,00 | 0,00 |

Top jetlerinde E2−E1 farkı −14,49 yüzde puandı [%95 eşli GA −16,33 ile −12,76]. P−E3 farkı top için −2,42 [−2,64 ile −2,19], QCD için −1,05 [−1,21 ile −0,90] oldu. Rastgele tek kenar, aynı sayıda rastgele kenar ve rastgele komşuluk için top Δp(top) sırasıyla +0,01, −0,50 ve +0,54 puandı. P’de ortalama Δu top için +0,1604, QCD için −0,0161 idi. Diğer geri yüklemeler, medyanlar, güven aralıkları, e ve latent normları ayrı dosyalarda. [Etki grafiği](results/pilot_etkileri.png), [eşli farklar](results/pilot_paired_contrasts.csv)

**Yorum.** Bu model ve örneklemde AB dışındaki komşuluk ile doğrudan Φ dalı, top skoru üzerinde AB kenarının tek başına kapatılmasına kıyasla daha büyük etki gösterdi. E3’e AB dışındaki kenarları geri yüklemek top skorunu 14,02 puan artırdı. P’de nominal uç ΦI2 çıktılarını geri getirmek top skorunu 12,05 puan artırdı. Kısmi geri yüklemeler, doğrusal olmayan ağın farklı müdahale koşullarındaki tepkisini ölçüyor.

## 5. Açık riskler ve sonraki adım

Şekil 16’nın üretiminde bu commit’in ve aynı slot seçiminin kullanılıp kullanılmadığı açık. Şekil 16 ile önceki Şekil 18 enerji sırasını tarif ediyor. Pilotun ana uçları özgün test akışındaki pT sırasından geldi. Enerji tanısı yalnızca uç çifti değişen 55 top ve 19 QCD jeti içerdiği için bu farkın sınaması sınırlı. Dört-momentum kaynağı simülasyon ve güven aralıkları beş test penceresinden seçilen jetler için keşifseldir. [Ana çalışma §3.1–3.2 ve §6](https://arxiv.org/html/2501.05656v1), [Önceki çalışma §5](https://arxiv.org/abs/2210.04371)

Ölçülen hızla 10.000 jet yaklaşık 16 saniye nominal çıkarım veya tüm pilot doğrulamalarıyla yaklaşık 5,1 dakika gerektirir. Bir müdahalenin ek ileri hesabı, paylaşılan Φ/ΦI sonrasında 10.000 jet için yaklaşık 4–6 saniyedir. Daha geniş araştırma için birincil eşli karşıtlıklar, kinematik dilimler ve pT/enerji uç seçimi önceden belirlenebilir. Bu pilotun ölçtüğü sonuç, sabit model içindeki kontrollü müdahalelerin uygulanabilirliğidir.

