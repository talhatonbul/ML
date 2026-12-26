# İlerleme ve aşama geçişleri

## Aşama 6 · Geçti

Özgün model, iki önceki örneklemde 64’er jette CPU üzerinde yeniden yürütüldü. Ayrıştırma, açık P akışı, sabit normalizasyon ve tam geri yükleme eşlik sağladı. Ham Aşama 4 ölçümleri, karar geçişleri, AUC ve eşli aralıklar bağımsız hesaplandı. Eşik ve dört boyutlu projektör yalnızca kalibrasyon jetlerinden eşleşti. Önceki raporlardaki E1 pilot gösterimi +0,60 yerine doğru iki ondalıkla +0,61 yüzde puandır. İlk sonuç dosyaları korundu. Tarihsel Şekil 16/18 üretim zinciri açık kaldı. [Denetim](stage6/audit.json), [Yuvarlama düzeltmesi](stage6/report_correction.json), [Tarihsel kanıt](stage6/historical_evidence.json)

Plan kapısı geçildi. Aşama 7 yalnızca yeni, ayrık 10.000 jette yürütülecek. Fiziksel sınırlar ve ölçekler Aşama 4 kalibrasyonundan donduruldu. [Yeni örneklem](stage7/sample_identity.json), [Fizik kuralları](stage8/frozen_physics.json)

Aşama 7 ara kontrolü, iki float32 nominal/müdahaleli EDL belirsizlik kütlesinin (u) farkı float64 cebirsel farkından 2,10×10⁻⁷ ayrıldığında durdu. Cebirsel özdeşlik artık float64'te, float32 çıkarımındaki yuvarlama ayrıca denetleniyor. Model eşliği toleransları, hipotezler ve tüm istatistiksel kabul ölçütleri korundu. Yarım koşunun verileri kullanılmadan yeniden çalıştırıldı. [İlk koşu](stage7/run.log)

## Aşama 7 · Geçti

10.000 jette sabit CPU model eşliği, padding, tam geri yükleme, karar eşiği ve aralık hash kontrolleri geçti. Birincil eşli aralıklar ve çok seedli kontroller hesaplandı. NumPy mantıksal alanlarının JSON yazımı yerel Python türlerine dönüştürülerek tekrar doğrulandı. Aşama 8 için plan öncesinde dondurulan kalibrasyon kuralları doğrulandı. [Doğrulama](stage7/verification.json), [Eşli etkiler](stage7/paired_contrasts.csv), [Karar geçişleri](stage7/threshold.csv)

## Aşama 8 · Geçti

Tam jet ve 60 slot fizik ölçütleri hesaplandı. Kalibrasyon ve bağımsız testte aynı fizik tertilleri, eşleme ve koşullu analiz uygulandı. Temsil müdahalesinin önceden belirlenen geçiş koşulları ayrı kaydedildi. Aşama 9 için sayısal bulgular ve sınırlar birleştirilmeye hazır. [Doğrulama](stage8/verification.json), [Eşleme dengesi](stage8/matching_balance.csv), [Yön müdahalesi kapısı](stage8/activation_patch_gate.json)

## Aşama 9 · Geçti

Raporun ölçüm tablosu, 47 yerel kanıt bağlantısı, beş sunum grafiği ve sabit örnek jet izi doğrulandı. Eski dosya hash'leri aynı. Aşama 8'de, açıya göre eşlenmiş Top jetlerinin birinci eksen farkı 4,40 temsil birimi koşulunu sağlamadı. Plan gereği ek temsil değiş tokuşu yapılmadı. Çalışma bilimsel odak seçimi için kullanıcıya teslim edildi. [Rapor](../../PFIN_ILERI_ARASTIRMA_RAPORU.md), [Teslim doğrulaması](stage9/verification.json)
