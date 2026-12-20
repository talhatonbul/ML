# LHC ve ML — İlk literatür taraması ve proje adayları
*20 Aralık 2026 · Araştırma notu · Henüz deney yapılmadı*

## Bugün hangi çalışmayı neden okumalıyım?

**Birinci okuma önerisi** [The Higgs boson machine learning challenge (2015), PDF s. 19, Tablo 1](https://proceedings.mlr.press/v42/cowa14.pdf#page=19). Kütle kestiriminin hesaplanamadığı olaylar sinyalde %3,3, arka planda %21,8. Bu oranlar ağırlıksız olay frekanslarıdır. Modelin bu fiziksel bilginin yokluğundan ne kadar yararlandığı ve yararlandığı bilginin hangi olaylarda gerçekten ek ayrım gücü sağladığı araştırılabilir.

İkinci okuma [ATLAS'ın kuark/gluon jet etiketleme çalışması (2024), Şekil 4](https://wrap.warwick.ac.uk/id/eprint/184698/1/Aad_2024_Chinese_Phys._C_48_023001.pdf#page=8). BDT'nin gluonları ayırma gücü daha yüksek, fakat simülasyon-veri farkı da yüksek momentumda daha belirgin. Başarımı artıran ek bilginin üreteç değişiminde de güvenilir kalıp kalmadığını incelemek değerli.

**Birinci karar:** HiggsML'yi fiziksel davranış incelemesi açısından öncelikli bir pilot aday olarak tutalım. Jet etiketleme ikinci aday. İki alanda da ciddi öncül çalışmalar var; aşağıdaki dar sorular henüz özgünlüğü kanıtlanmış proje konuları değildir. ALICE, CMS parçacık akışı, CMS top jetleri ve iz rekonstrüksiyonunda da somut araştırma soruları bulunuyor, ancak veri veya donanım engelleri var.

| Aday | Somut başlangıç | Laptop uyumu | İlk karar |
|---|---|---|---|
| A. Higgs olayları | MMC hesaplanabilirliği ve sınıf ayrımı | Yüksek | Yakın literatür ve küçük tabular pilot |
| B. Kuark-gluon jetleri | BDT ek ayırma gücü / üreteç farkı | Yüksek-orta | Daraltılmış simülasyon pilotu |
| C. ALICE parçacık tanıma | Eksik TOF/TRD sinyali ve yüksek momentumda kaon tanıma | Asıl veri kapalı | Beklet |
| D. CMS parçacık akışı | Düşük momentumlu nötr hadron sayısı farkı | Belirsiz | Güncel sonuç ve model/veri erişimi kontrolü |
| E. CMS top jetleri | İzlerin darbe parametresi bilgisiyle başarım değişimi | Orijinal eğitim ağır | Beklet |
| F. HL-LHC izleri | Fiziksel ve teknik verimlilik ayrışıyor | Küçük alt örnek mümkün, asıl eğitim ağır | Beklet |

## 1. LHC'de ML nerede kullanılıyor?

Bir proton-proton çarpışması doğrudan parçacık listesi biçiminde okunmaz. Dedektör sinyallerinden iz ve enerji kümeleri, bunlardan fizik nesneleri, nesnelerden de olaylar oluşturulur. Aşağıdaki aşamalar farklı fizik problemleridir. Aynı sinir ağı mimarisini kullanmaları aynı bilimsel soruyu çözdükleri anlamına gelmez.

| Aşama | Fizik problemi | ML kullanımı |
|---|---|---|
| Tetikleme (trigger) | Çok sayıdaki çarpışmadan kaydedilecek olayları sınırlı zaman ve bant genişliğinde seçmek | Hızlı sınıflandırıcı, AE/VAE, FPGA çıkarımı |
| İz rekonstrüksiyonu | Dedektör noktalarını aynı yüklü parçacığın yörüngesiyle ilişkilendirmek | Grafik tabanlı kenar sınıflandırma ve iz oluşturma |
| Parçacık tanıma (PID) | Benzer momentumlu pion, kaon, proton vb. türleri dedektör tepkisinden ayırt etmek | Tabular ML, attention, çok değişkenli olasılık modelleri |
| Parçacık akışı | İz ve kalorimetre sinyallerini bir araya getirerek tür ve dört-momentum kestirmek | Grafik sinir ağı, sınıflandırma ve regresyon |
| Jet etiketleme | Hadronlardan oluşan jetlerin kökenine ilişkin bilgi çıkarmak | BDT, CNN, parçacık kümeleri ve GNN |
| Fizik analizi | Higgs gibi nadir sinyali benzer arka plandan seçmek | BDT, DNN, ağırlıklı olay sınıflandırması |
| Simülasyon / düzeltme | Model değişikliklerini ve dedektör etkilerini fizik ölçümünde hesaba katmak | Yoğunluk oranı / yeniden ağırlıklandırma, unfolding |

Bugünkü kaynaklar gerçek veri ile simülasyon arasında ayrım gözetiyor. ATLAS jet makalesi ölçüm ve MC'yi karşılaştırıyor. HiggsML, ADC2021 ve incelenen birçok rekonstrüksiyon modeli ise deneyle ilgili simüle edilmiş veri üzerinde çalışıyor. Simülasyon başarımı tek başına gerçek LHC verisinde geçerli sonuç değildir.

## 2. İnceleme kartları

### A. HiggsML — Kütle tahmininin varlığı kararın ne kadarını açıklıyor?

**Makale ve somut bulgu.** [HiggsML challenge, PDF s. 18–19, §5.2 ve Tablo 1; Ek B s. 33](https://proceedings.mlr.press/v42/cowa14.pdf#page=19). H → ττ sinyalinin bozunma ürünleri arasında görünmeyen nötrinolar bulunduğundan Higgs kütlesini kestirmek zordur. Veri, görünür bozunma ürünleri, jetler, eksik enine momentum ve türetilmiş değişkenler içerir. DER_mass_MMC faz uzayı üzerinden yaklaşık bir kütle hesaplar; bazı olay geometrilerinde sonuç bulunamaz. Tablo 1'deki sınıf-koşullu frekansların oranı 21,8/3,3 ≈ 6,6. Bu, maskenin kullanılmasının fiziksel anlam taşıyabileceğini gösterir. [Şekil 7](https://proceedings.mlr.press/v42/cowa14.pdf#page=15) ise sınıflandırma skoru eşiğinin fiziksel seçim metriğini etkilediğini gösteriyor.

**Zaten yapılmış olan.** Organizatörler eksik değişkenleri açıklamış. [Díaz-Morales ve Navia-Vázquez (2015), §4.2](https://proceedings.mlr.press/v42/diaz14.pdf#page=6) jet sayısı ile MMC mevcudiyetinden sekiz gösterge üreterek eksikliği bilerek model girdisine katmış. [Melis (2015), §3](https://proceedings.mlr.press/v42/meli14.pdf#page=3) ve [Chen & He (2015), §4–5](https://proceedings.mlr.press/v42/chen14.pdf#page=6) de eksik bilgiyi ele alıyor. Dolayısıyla eksiklik göstergesi eklemek yeni fikir değildir.

**Açık olabilecek fark.** Kütle kestiriminin başarısızlığına ait ek ayrım bilgisini, jet sayısı ve diğer fiziksel gözlemlerle zaten açıklanabilen ayrım bilgisinden ayırmak. Bu ek bilginin farklı geometrilerde ve fiziksel ağırlıklandırmayla korunup korunmadığını ölçmek. İlk taramada bu dar koşullu ayrımı ayrıntılı raporlayan güvenilir bir çalışma belirlenemedi; bunun özgünlük kanıtı olmadığını unutmayalım.

**Rakip açıklamalar**

- H1: MMC mevcudiyeti aslında jet sayısı, görünür ττ geometrisi ve MET gibi fizik bilgilerini tekrar kodlamaktadır. Bu değişkenleri hesaba kattığımızda maskenin ek ayrım gücü azalır.
- H2: Bu değişkenler benzer tutulduğunda bile çözümün bulunabilmesi, modelin diğer girdilerden kolayca öğrenemediği ek bir topoloji bilgisi taşımaktadır. Ek kazanç ilgili alt gruplarda sürer.
- H3: Gözlenen yarar ağırlıksız örneğin sınıf bileşimine veya kestirim algoritmasına özgüdür; ağırlıklı testte zayıflar. Bu veriyle algoritma artefaktı ve fiziksel bilgi tamamen ayrıştırılamayabilir.

**En küçük kontrollü deney (öneri).** R=1, MMC yok; x, MMC dışındaki 29 fizik değişkeni olsun. Aynı bağımsız veri bölümleri, aynı ön işleme, ağırlıklandırma ve model kapasitesiyle üç model:

1. A: x → sinyal skoru.
2. B: (x,R) → skor; A→B maskenin ek öngörü değerini sınar.
3. C: (x,R,MMC) → skor; MMC geçerli değilse eğitim bölümündeki sabit bir değerle doldurulur. B→C sayısal kütle kestiriminin katkısını ölçer.

Jetlere ait diğer yapısal eksiklikleri aynı şekilde kodla. Model, MMC dışındaki değişkenlerin eksikliklerinden MMC maskesini tahmin edebilir; bu H1'in bir parçasıdır. Mantıksal olarak çelişen jet veya kütle değerleri üretme. R'yi aynı olayda keyfî biçimde değiştirerek fiziksel karşı-olgusal çıkarım yapma.

- **Kontrol:** 0, 1 ve ≥2 jet; görünür kütle, MET ve görünür ürünlerin açısal ayrımı için yeterli istatistiğe sahip kaba dilimler. A ve B'yi aynı olaylarda, ayrıca MMC geçerli/geçersiz dilimlerde karşılaştır. Katı kütle değeri katkısını yalnız MMC geçerli olaylarda da raporla.
- **Temel model:** L2 lojistik regresyon; ardından derinliği sınırlı Gradient Boosting / LightGBM. A→B farkı model kapasitesiyle kaybolursa bilgi zaten temsil ediliyor olabilir.
- **Ölçümler:** Ağırlıklı ve ağırlıksız ROC-AUC, ağırlıklı sinyal verimi ortak arka plan kabulünde, AMS (yarışma metriği) ve Brier skoru. Her modelin eşiğini sadece validation'da belirle. Alt dilimlerde ağırlık toplamını ve örnek sayısını raporla. Önce örneğin %1 arka plan kabulü; seyrek dilimlerde bu oranın güvenilir olmayabileceğini göster.
- **Belirsizlik:** Aynı test olayları için eşleştirilmiş bootstrap (%95 aralık), üç eğitim tohumu, önceden tanımlı dilimler. Etkin ağırlıklı örnek büyüklüğü (Σw)²/Σw² ile kontrol. Çok sayıda dilimde tesadüfi bulguyu önlemek için ana hipotezi baştan sabitle.
- **Sızıntı:** EventId, Label, Weight, KaggleSet, KaggleWeight model girdisi olmayacak. Olay ağırlığı yalnız fizik değerlendirmesi ve açıkça belgelenen eğitim hedefi için. Ağırlık normalizasyonunu organizatörlerin protokolüne göre yap. Eşik ve hiperparametre testte seçilmeyecek.
- **Bırakma:** Ek kazanç tekrarlanamazsa ya da önceki çalışma aynı koşullu soruyu zaten yanıtlamışsa yeni katkı iddiasından vazgeç. Olumsuz sonuç yine maskenin hangi işlevi tekrar ettiğini anlamak için yararlı olabilir. Bir basit modelde sonuç almak tarihsel kazanan modelin iç çalışma biçiminin kanıtı değildir.

**Veri ve maliyet.** [CERN Open Data record 328](https://opendata.cern.ch/record/328) — 818.238 simülasyon olayı, tek dosya, 186,5 MiB; CC0. [Veri dokümantasyonu](https://opendata.cern.ch/record/329). [Kazanan modelin kodu](https://github.com/melisgl/higgsml) MIT lisanslı, ancak tarihsel çalışma ortamının yeniden çalıştırılabilirliği doğrulanmadı. Önce tarihsel koda bağımlı olmayan kendi küçük modelimiz. İlk pilot için özgün Kaggle bölümlerini koruyarak, eğitimden 50.000 ve bağımsız doğrulama/testten örneğin 10.000–20.000'er olay seçilebilir. Alt gruplarda nadirlik varsa veri artırılır. 4–8 çekirdek ve 8–16 GB RAM varsayımıyla 0,5–2 GB işlem belleği ve birkaç dakika ile 30 dakika arası ilk model karşılaştırması planlama tahminidir. Tam bootstrap ve tekrarlı eğitim daha uzun sürebilir.

**Özgünlük kontrolünde ikinci tur.** [FAIR Universe HiggsML Uncertainty Dataset and Competition (2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/76d9dd096d9469d6b7e732f0cddb51b3-Abstract-Datasets_and_Benchmarks_Track.html) fiziksel sistematiklerin hesaba katıldığı daha güncel karşılaştırma için önemli. [Açık veri](https://zenodo.org/records/15131565), [kod](https://github.com/FAIR-Universe/HEP-Challenge). Aynı MMC değişkeni ve sistematik değişim altında kullanılabilirlik doğrulanmadan bu veriyle doğrudan test vaat etmiyoruz.

### B. Jet etiketleme — Ek şekil bilgisinin simülasyonlar arası aktarımı

**Makale ve somut bulgu.** [ATLAS, Performance and calibration of quark/gluon-jet taggers using 140 fb⁻¹ of pp collisions at 13 TeV (2024), §V, VIII, Şekil 4](https://doi.org/10.1088/1674-1137/acf701). Çalışmada gerçek veri ve simülasyon kullanılarak jetlerin quark/gluon bakımından zengin örneklerinden ayırma gücü kestiriliyor. BDT, iz sayısına ek olarak jet momentumu ve izlerin uzaysal/enerji dağılım bilgilerini kullanıyor. Şekil 4'te %50 kuark çalışma noktasında gluon reddi iz sayısı etiketleyicisinde yaklaşık %90, BDT'de %93. Veri-simülasyon uyumsuzluğu jet pT yükseldikçe büyüyor; BDT için fark daha belirgin. Yazarlar bunu gluon modellemesine bağlıyor. Bu açıklama fiziksel olarak makul: gluon ve kuark renk faktörleri farklı olduğundan yayılan parçacıkların sayısı ve dağılımı farklıdır.

**Zaten yapılmış olan.** [Performance versus Resilience in Modern Quark-Gluon Tagging (2023), Şekil 5–8](https://arxiv.org/pdf/2212.10493#page=9) farklı üreteçlerle eğitme/test etme, güven dağılımları ve alt yapı değişkenlerini zaten inceliyor. Örneğin Şekil 6'da HERWIG ile tutarlı eğitim ve testte çok yüksek güvenli gluon kararları daha seyrek. [Systematics of quark/gluon tagging (2017)](https://arxiv.org/abs/1704.03878) üretim modelinin etkisini kapsıyor. [2025 tarihli quark/gluon model açıklama çalışması](https://arxiv.org/abs/2507.21214) ilişkili gözlemlenebilirlerin önemi ve korelasyonlardan kaynaklanan atıf sorununu ele alıyor. Bu nedenle yalnızca Pythia'da eğitip Herwig'de test etmek katkı değildir.

**Açık olabilecek fark (daha dar).** Sabit ve dar jet pT bandında, *yüklü parçacık sayısı aynı olduğunda* yüklü parçacıkların açısal yayılımının ek ayırma gücü ile tüm jet parçacıklarının yayılımının ek gücü, farklı üreteçlerde aynı kararlılıkta mı? Bu, ATLAS'ın iz tabanlı BDT'sini motivasyon olarak kullanır; açık örneklerde dedektör izi yerine parçacık düzeyi yüklü parçacık vekili kullanılacaktır.

- H1: Üreteç farkı büyük ölçüde parçacık sayısı, pT ve y dağılımındaki değişimden gelir. Ortak destekli eşleştirme sonrasında şekil değişkeninin ek kazancı benzer olur.
- H2: Aynı çoklukta bile üreteçlerin hadronlaşma ve açısal dağılımları farklıdır. Ek şekil değişkeninin katkısındaki üreteç farkı sürer.
- H3: Yüklü parçacık tanımı veya yumuşak parçacık eşiği görünür farkın bir bölümünü belirler. Önceden tanımlı pT eşikleri ile duyarlılık kontrolünde fark değişir.

**Pilot.** Her iki üreteçte de önce uds kuarklar ve gluonlar, aynı kinematik seçki. Nch (yüklü parçacık sayısı), jet pT ve |y| temel özellikleri. A temel lojistik/BDT, B A + yüklü parçacık girth, C A + tüm parçacık girth. Girth, parçacık pT ile ağırlıklandırılan jet ekseninden açısal uzaklık ortalamasıdır. Y ve φ farkını doğru hesapla (φ mod 2π). Ortak jet eksenini kullan; yükü güvenilir PDG eşlemesiyle belirle, sıfır dolguyu sayma.

Aynı Pythia-trained modeli Pythia ve Herwig testlerinde değerlendir; Herwig-trained karşı kontrolü de kur. Her sınıfta Nch/pT/|y| ortak destekli dilimlerinde aynı ağırlık hedeflerine göre tekrar test et. Bu eşleştirme yalnız değerlendirme için etiket kullanır; üretim ortamı kalibrasyonu değildir. Standart ve eşleştirilmiş dağılımlardaki A→B ve A→C farklarını ayrı ölç. Sinyal olarak kuark seçildiğinde %50 kuark verimindeki gluon reddi ve ΔAUC ana metrikler. Bağımsız testte bootstrap ve üç tohum. Küçük örnek veya ortak destek kaybı varsa sonuca gitme. Şekil değişkenleri için daha önceki çalışmaların aynı koşullu kıyası içerdiği bulunursa ele.

**Veri ve maliyet.** [EnergyFlow veri dokümantasyonu](https://energyflow.network/docs/datasets/) — bir üreteçten 100.000 jetlik tek dosya indirmek mümkün. [Pythia (Zenodo 3164691)](https://doi.org/10.5281/zenodo.3164691), [Herwig (3066475)](https://doi.org/10.5281/zenodo.3066475). Tek parça yaklaşık 100–110 MB sıkıştırılmış; iki üreteç ~200–220 MB planlaması makul. İkisini tek tek açıp özet özellikleri çıkar, tamponlanmış 3B diziyi aynı anda bellekte tutma. Veri lisans metni bu taramada kesin doğrulanamadı; yalnız kaynak bağlantısını veriyoruz, veri yeniden dağıtılmayacak. [EnergyFlow kodu ve GPL-3.0-or-later lisansı](https://github.com/thaler-lab/EnergyFlow/blob/master/LICENSE). 50k jet/üreteç pilot, birkaç GB RAM ve 5–45 dakika varsayımsal CPU süresi; hız üreteç dosyalarının açılmasına ve özellik hesabına bağlı.

**Sınırlar.** Bu örnekler 14 TeV olay üretimi, 500–550 GeV jet pT ve belirli üretim topolojisine sahip. ATLAS'ın 13 TeV geniş pT aralıklı gerçek ölçümünü yeniden üretmez. En fazla, seçilen parçacık düzeyi vekilde bir mekanizma test edilir. [CMS Open Data ile CWoLa ve TopicFlow (2025)](https://arxiv.org/abs/2312.03434) gerçek veriyle model karşılaştırmasına giden yol; tam metin/veri hazırlama maliyeti ayrıca incelenecek. Karar: yedek güçlü pilot, özgünlük riski yüksek.

### C. ALICE — Eksik dedektör sinyali hangi koşulda yararlı bilgi?

[Machine-learning-based particle identification with missing data (2024), §2.1, §3, §4.4 Şekil 5 ve 7](https://doi.org/10.1140/epjc/s10052-024-13047-3). TPC, TOF ve TRD ölçümlerinden parçacık türü tahmini. Attention modeli mevcut özellikleri işleyip kaon ayırmada yüksek momentumda daha az performans kaybı gösteriyor. Yazarlar eksiklik tiplerini, alternatif imputation yöntemlerini ve momentum dilimlerini zaten araştırmış. Veri 13 TeV MC, gerçekçi dedektör koşulu simülasyonu.

- **Soru:** Aynı pT ve TPC tepkisi bandında TOF'un bulunmaması, fiziksel ayırma gücü kaybı mı yoksa seçim bilgisi mi oluşturuyor?
- **Rakip açıklamalar:** TOF'un gerçek ölçümü ek hız bilgisi sağlar; veya eksiklik belirli momentum/geometri/koşulları işaret eder ve sınıf olasılığına yardım eder. Her iki durum farklı koşullandırma/maskeleme sonuçları doğurur.
- **Pilot (erişim olursa):** Mevcut ölçümlerde özgün dedektör eksiklik desenlerini kullan; eksiklik-göstergesi modeline karşı tam ölçüm modelini eşleşen alt gruplarda kaon precision-recall ve sabit saflıkta verim ile test et. Rastgele yapay maske gerçek dedektör eksikliğinin eşdeğeri sayılmaz.
- **Zaten yapılan / fark / çürütme:** Şekil 5–7 ve ek materyal zaten eksik ve tam veri performansı içeriyor. Dar katkı koşullu desen ve skor mekanizması olabilir; tam ek ve ilgili [düzeltme](https://doi.org/10.1140/epjc/s10052-024-13429-7) görülmeli. Aynı koşullu analiz bulunursa ele.
- **Karar:** Yazarlara göre veri ALICE dışına açılamıyor. [Kod açık](https://github.com/KamilDeja/PID_with_missing_data), fakat asıl veri olmadan bu sonuç yeniden sınanamaz. Lisans ve eşdeğer etiketli veri doğrulanmadı. Şimdilik seçme.

### D. CMS — Parçacık akışı ve düşük pT nötr hadronlar

[Machine Learning for Particle Flow Reconstruction at CMS (2022 ön baskı / 2023 konferans yayını), §3–4, Şekil 3](https://arxiv.org/pdf/2203.00330#page=6). CMS Run 3 simüle edilmiş dedektör sinyal elemanlarından grafik ağı sınıf ve momentum tahmin ediyor. Başka süreç simülasyonunda da değerlendirilmiş. Şekil 3 genel uyuma rağmen pT<10 GeV nötr hadronlar ve elektron çokluğunda standart PF ile farkı ortaya koyuyor.

- **Soru:** Fark düşük enerjili kümelerin eşleştirilmesi/sınıf tayininden mi, momentum regresyonunun olayları 10 GeV altına/üstüne taşımasından mı geliyor?
- **Pilot:** Aynı olaylarda truth eşleştirmesiyle tür karışıklık matrisi, pT göç matrisi, nötr hadron verimliliği ve yanlış tanı sayısını ayır. Sabit eşleştirme tanımı ile model çıktısına erişim gerek. PF de hatalı olabilir; truth referansı gerekli.
- **Zaten yapılan / fark / çürütme:** Çalışmada parçacık ve jet/MET dağılımları karşılaştırılmış. Öneri göç ve sınıflandırma farkının ayrımı. [CMS 2025 MLPF güncellemesi](https://twiki.cern.ch/twiki/bin/view/CMSPublic/DPSNoteMLPFEPS2025) bu eski farkı gidermiş veya ayrıntılı incelemiş olabilir; önce güncel sonucu kontrol et.
- **Karar:** [jpata/particleflow](https://github.com/jpata/particleflow) başlangıç noktası. Uygun eğitimli CMS modeli ve aynı etiket/çıktıya erişim bu turda doğrulanmadı. Tam eğitimi CPU'ya yükleme; erişim bulunana kadar beklet.

### E. CMS — Top jetlerinin görüntü olarak sınıflandırılması

[End-to-End Jet Classification of Boosted Top Quarks with the CMS Open Data (2021 ön baskı / 2022), Tablo II ve §V](https://arxiv.org/pdf/2104.14659#page=4). Simüle edilmiş CMS açık veri örneklerinde CNN, çok kanallı dedektör görüntüleriyle top jetini ayırıyor. Tüm sekiz kanal ile AUC 0,9824 ve %1 yanlış tanıda yaklaşık %66 sinyal verimi. İz pT katmanına d0 ve dz darbe parametresi katmanlarının eklenmesi bilgi taşıyor. Yazarların açıklaması B-hadron bozunumlarından gelen yer değiştirmiş izlerle ilişkili.

- **Soru:** Ek darbe parametresi bilgisinin ayırma gücü ne ölçüde ağır çeşni bozunumlarının izlerinden, ne ölçüde bu izlerin jet içindeki diğer parçacıklarla ilişkili konumundan doğuyor?
- **Hipotezler:** Ayrım yalnız yüksek |d0| iz sayısıyla açıklanabilir veya konum-enerji ilişkisi ilave bilgi sağlar. Önce basit özet ile tam konumsal modele aynı alt gruplarda bak; fiziksel olarak olanaksız görüntü oluşturma. pT ve jet kütlesi eşleştirmesiyle ΔAUC ve %1 FPR'da TPR.
- **Zaten yapılan / fark / çürütme:** Yazarlar kanal çıkarımı ve fiziksel yorum yapmış. Tekrar kanal karşılaştırmak yeterli olmaz; [A Detailed Study of Interpretability of Deep Neural Network based Top Taggers (2022)](https://arxiv.org/abs/2210.04371) tam metni ile koşullu ilişki araştırmasının örtüşmesi kontrol edilmeli. Orijinal makalenin Ek A'sında hızlandırıcılarda bile önemli eğitim süresi raporlanıyor.
- **Karar:** Açık ham simülasyon referansları mevcut, gerekli sekiz kanallı işlenmiş küçük veri/önceden eğitilmiş model ve lisans doğrulanmadı. Basitleştirilmiş veriyle B-hadron hipotezini asıl CNN için doğrulanmış sayamayız.

### F. HL-LHC — İz rekonstrüksiyonunda geometrik ve model kaynaklı verim kaybı

[Performance of a Geometric Deep Learning Pipeline for HL-LHC Particle Tracking (2021), Şekil 5](https://arxiv.org/pdf/2103.06995#page=5). Simülasyon noktalarını grafik kenarlarından yörüngelere bağlayan yöntem; düşük pT'deki fiziksel verim teknik verimden oldukça düşük. Yazarlar 100–300 MeV için sırasıyla %43 ve %82 bildiriyor. Teknik verim izlenebilir sayılan parçacıkları, fizik verimi daha geniş fizik hedefini temel alır.

- **Soru:** İz kurma kaybının, yetersiz dedektör noktası/geometri ile öğrenilmiş grafik bağlantısı arasında ayrılması. Düşük pT'de eğrilik veya çakışan izler grafiği zorlaştırabilir.
- **Pilot:** Ortak reconstructable tanımı kullan; hit sayısı ve η dilimlerinde gerçek kenarların grafik oluşturma aşamasında bulunma oranı, ardından sınıflandırıcı kenar recall'u. Kenar eksikse öğrenilmiş skora suç yüklenemez.
- **Zaten yapılan / fark / çürütme:** Kaynak doğrudan fizik/teknik ayrımını yapıyor, aşamaları da raporluyor. Daha dar koşullu hata ayrıştırması lazım. [TrackML](https://www.kaggle.com/competitions/trackml-particle-identification/data) verileri var; küçük örnek dosyası, ağırlıklar ve lisans ayrı teyit edilmeli. Gürültüyü kaldırılmış eğitimle aynı koşulları korumak gerekir. Asıl tam eğitim ağır olduğundan bugün seçme.

## 3. Tarama günlüğü ve kaynak listesi

Aşağıdaki 20 ana yayın kaydı farklı yayın veya araştırma sonuçlarıdır; aynı makalenin DOI ve arXiv sürümü bir kez sayılmıştır. İlk altı kartta yöntem/sonuç/tablo veya şekil açıklamaları ve ilgili bölümler kontrol edildi; bu tam metinlerin her satırının okunması anlamına gelmez. Diğer kaynaklar yakın literatür kontrolü veya sonraki tarama için seçildi. Açık veri sayfaları bu sayıya dahil değil.

| # | Kaynak | Erişim / bulgu / bu projedeki yeri |
|---|---|---|
| 1 | [ATLAS, Evidence for the Higgs-boson Yukawa coupling to tau leptons (2015)](https://arxiv.org/abs/1501.04943) | Özet; gerçek 7–8 TeV Run 1 ττ analizi. Benchmark için fizik bağlamı. |
| 2 | [Adam-Bourdarios vd., The Higgs boson machine learning challenge (2015)](https://proceedings.mlr.press/v42/cowa14.pdf) | Seçili tam metin; Tablo 1, Şekil 7, Ek B. Aday A. |
| 3 | [Díaz-Morales & Navia-Vázquez, Optimization of AMS using Weighted AUC optimized models (2015)](https://proceedings.mlr.press/v42/diaz14.pdf) | §4.2; eksik maskeleri ve AMS optimizasyonu. Basit maskeyi yeni fikir olmaktan çıkarıyor. |
| 4 | [Melis, Dissecting the Winning Solution of the HiggsML Challenge (2015)](https://proceedings.mlr.press/v42/meli14.pdf) | Seçili metin; kazanan NN topluluğu ve ön işleme. Modeli taklit etme/karşılaştırma olanağı. |
| 5 | [Chen & He, Higgs Boson Discovery with Boosted Trees (2015)](https://proceedings.mlr.press/v42/chen14.pdf) | Seçili metin; boosting ve doğal eksik değer işleme. Maskeli basit yöntemle karşılaştırılabilir. |
| 6 | [FAIR Universe HiggsML Uncertainty Dataset and Competition (2025)](https://proceedings.neurips.cc/paper_files/paper/2025/hash/76d9dd096d9469d6b7e732f0cddb51b3-Abstract-Datasets_and_Benchmarks_Track.html) | Özet/veri deposu; sistematik belirsizlikli benchmark. Aday A'nın sonraki kontrolü. |
| 7 | [ATLAS, Performance and calibration of quark/gluon-jet taggers (2024)](https://doi.org/10.1088/1674-1137/acf701) | Seçili tam metin, Şekil 4–5; gerçek veri ve MC. Aday B. |
| 8 | [Performance versus Resilience in Modern Quark-Gluon Tagging (2023)](https://arxiv.org/abs/2212.10493) | Seçili tam metin, Şekil 5–8; MC üreteç aktarımını zaten inceliyor. |
| 9 | [Systematics of quark/gluon tagging (2017)](https://arxiv.org/abs/1704.03878) | Özet; çoklu üreteçler ve teorik farklılıklar. Özellikle benzer adayları elemek için. |
| 10 | [How to Deep-Learn the Theory behind Quark-Gluon Tagging (2025 ön baskı)](https://arxiv.org/abs/2507.21214) | Özet; fizik değişkenleri, açıklama ve korelasyon. B için yakın literatür. |
| 11 | [Quark-versus-gluon tagging in CMS Open Data with CWoLa and TopicFlow (2025)](https://doi.org/10.1007/JHEP08(2025)024) | Özet; gerçek 2011 verisi ve simülasyon. Z+jet ve dijet karışımlarıyla öğrenme. Tam metin açılmadı. |
| 12 | [Machine-learning-based particle identification with missing data (2024)](https://doi.org/10.1140/epjc/s10052-024-13047-3) | Seçili tam metin, §4.4 ve veri/kod açıklaması. Aday C; kapalı veri. |
| 13 | [A Neural-Network-defined Gaussian Mixture Model for particle identification applied to the LHCb fixed-target programme (2022)](https://arxiv.org/abs/2110.10259) | Özet; PID skor dağılımını veri-temelli olarak modelleme. Etiketli kontrol verisi erişimi belirsiz. |
| 14 | [Machine Learning for Particle Flow Reconstruction at CMS (2022/2023)](https://arxiv.org/abs/2203.00330) | Seçili tam metin, Şekil 3. Aday D. |
| 15 | [End-to-End Jet Classification of Boosted Top Quarks with the CMS Open Data (2021/2022)](https://arxiv.org/abs/2104.14659) | Seçili tam metin, Tablo II, §V, Ek A. Aday E. |
| 16 | [Performance of a Geometric Deep Learning Pipeline for HL-LHC Particle Tracking (2021)](https://arxiv.org/abs/2103.06995) | Seçili tam metin, Şekil 5; simülasyon ve iki verimlilik tanımı. Aday F. |
| 17 | [CMS, Reweighting simulated events using machine-learning techniques in the CMS experiment (2025)](https://cms-results.web.cern.ch/cms-results/public-results/publications/MLG-24-001/index.html) | Resmi özet/şekil açıklamaları; ttbar parametreleri ve NLO→NNLO, Fig. 10. Ağırlık kuyrukları ile kapanış başarımını araştırmak ilginç, fakat aynı örneklere erişim doğrulanmadı. |
| 18 | [OmniFold: A Method to Simultaneously Unfold All Observables (2020)](https://arxiv.org/abs/1911.09107) | Özet; dedektör etkisini ML ile düzeltmek. Tam iteratif çalışma ve sistematikler daha sonra. |
| 19 | [Autoencoders on FPGAs for real-time, unsupervised new physics detection at 40 MHz (2022)](https://arxiv.org/abs/2108.03986) | Seçili tam metin, mimari ve kayıp bölümü; simülasyon benchmark'ı. Boş yuva maskesi özgün öneri değil. ADC2021 [veri ve görev tanımı](https://mpp-hep.github.io/ADC2021/). |
| 20 | [Real-Time Anomaly Detection in the CMS Level-1 Trigger with AXOL1TL (2025)](https://repository.cern/records/41mt0-3w586) | Konferans özeti; 2024'ten beri CMS tetikleyicisinde gerçek uygulama. Donanım koşullarına özgü; açık veri/model doğrulanmadı. |

Ek kaynak (özet taraması): [A Detailed Study of Interpretability of Deep Neural Network based Top Taggers (2022)](https://arxiv.org/abs/2210.04371). Aday E'yi sınamak için. Önceki otoenkoder notunun önerdiği boş/dolu yuva katkısı, mevcut literatürdeki maskeleme yönteminden ayrıştırılmalı; mevcut prototip nedeniyle bu alanı seçmek zorunda değiliz.

**Arama dizileri (seçme)**

- Higgs: `HiggsML missing variables jet categories classifiers`, `HiggsML MMC missing classifier`, `Higgs Boson Discovery with Boosted Trees missing values`, `HiggsML Uncertainty Challenge`.
- Jet: `ATLAS performance calibration quark gluon taggers 140 fb`, `quark gluon tagging performance resilience Pythia Herwig`, `multiplicity conditioning matched multiplicity`, `CMS Open Data CWoLa TopicFlow`, `quark gluon correlated observables`.
- PID/rekonstrüksiyon: `ALICE particle identification machine learning incomplete data`, `LHCb neural-network Gaussian mixture model particle identification`, `CMS MLPF neutral hadron low pt`, `HL-LHC GNN TrackML tracking efficiency`.
- Diğer: `boosted top jets CMS open data impact parameter`, `CMS reweighting simulated events machine learning`, `ADC2021 autoencoder 40 MHz`, `CMS AXOL1TL real time 2025`.
- Veri ve kod: CERN Open Data, EnergyFlow, Zenodo, GitHub; INSPIRE/CDS üzerinden ilgili kayıtlar. Bazı arXiv HTML/PDF sayfaları erişilemediği için yayınevi, üniversite arşivi ve resmi deney sonuç sayfaları kullanıldı.

## 4. Yarınki karar

Bu ilk turda **asıl seçimi erteleyelim**. İki uygulanabilir aday üzerinde yakın yayınlar daha ayrıntılı okunmalı, özellikle A'nın MMC koşullu davranış sorusunun daha önce cevaplanıp cevaplanmadığı ve B'nin şekil/çokluk karşılaştırmasının literatürdeki tam farkı. Diğer alanları taramaya devam edeceğiz.

Öncelikli okuma sırası (yaklaşık 25–40 dakika, deney çalıştırmadan):
1. HiggsML §5.2, Tablo 1, Ek B (10 dk).
2. Díaz-Morales §4.2 (5 dk) — daha önce yapılmış olanı anlayalım.
3. ATLAS jet etiketleme §V, VIII ve Şekil 4 (10–15 dk).
4. Performance versus Resilience §3, özellikle Şekil 6 (10 dk).

Kayıtlı proje deposunda araştırma başlangıcında en son 17 Aralık tarihli Dense AE/model kontrolü commit'i bulundu. Önceki boş-yuva notu depoda belirlenen yolda yoktu. Bu rapor bağımsız olarak geniş alan taramasına başladı. Pilotlar çalıştırılmadı ve hipotezler doğrulanmadı. Literatürün eksiksiz tarandığı, önerilerin özgün olduğu veya gerçek LHC verisindeki bir model davranışının açık benchmark ile kanıtlanabileceği iddia edilmiyor.
