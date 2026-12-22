# LHC ve makine öğrenmesi · 10 proje adayının değerlendirilmesi

**İTÜ Fizik Mühendisliği — lisans ML ders projesi**  
22 Aralık 2026

## 1. Bu belgeyi nasıl değerlendirmeliyiz?

Amacımız, LHC fiziği için kullanılan bir ML modelinin neden belirli kararlar verdiğini veya neden belirli koşullarda farklı davrandığını anlamak. Bu davranışa ilişkin sınanabilir bir fiziksel ya da yöntemsel açıklama geliştirmek, projenin olası bilimsel katkısını oluşturacak.

Büyük modellerin çok daha fazla parametresi ve bileşeni bulunur. Bu, incelenmemiş davranışlar bulma olasılığını artırabilir. Öte yandan bir modelin küçük olması, fiziksel girdileri, veri temsili, öğrenme hedefi ve farklı koşullardaki davranışı açısından ayrıntılı şekilde incelendiği anlamına gelmez. Yayımlanmış bir modelin ağırlıklarına ve test verisine erişmemiz, modelin gerçek karar mekanizmasını incelememiz açısından özellikle değerlidir.

Adayları üç farklı araştırma türünde değerlendirdim.

- **Doğrudan model incelemesi.** Araştırmacıların eğittiği modelin kendi parametreleri ve aynı modelin kararları üzerinde çalışabiliriz.
- **Yeniden eğitim veya eşdeğer düzenek.** Açık veri ve yöntemi kullanarak kontrollü bir model eğitiriz. Sonuçlarımız bu model için geçerli olur. Özgün modelin birebir aynı davranışı gösterdiği varsayılmaz.
- **Matematiksel yöntem incelemesi.** Yayımlanmış eğitim kuralı, olasılık modeli veya karar hedefi üzerinde çalışırız. Öğrenilmiş parametrelerin içerdiği bilgiye dair doğrudan çıkarım yapamayız.

Bu ayrım, konu seçiminde özellikle önemli. Bir araştırma çok güçlü bir matematiksel katkı içerebilirken öğrenilmiş bir sinir ağını inceleme isteğine daha az uygun olabilir.

### 1 dakikalık karşılaştırma

| No. | Araştırma odağı | Çalışmadaki model | Bizim inceleme biçimimiz | Amacına yakınlık |
|---:|---|---|---|---|
| 1 | Fiziksel dönme simetrisi | Derin MLP, 100 nöronlu katmanlar ve model topluluğu | Aynı veriyle yeniden eğitim, eşlenik olay ve katman analizi | Yüksek |
| 2 | Jet maskeleme, enerji sistematikleri | Tablosal sınıflandırma, birden çok yöntem mümkün | Sabit bir modelin hatalı girdi temsiline tepkisi | Orta-yüksek |
| 3 | Üreteç ve dedektör ayrımı | Üç gizli katmanlı 50 nöronlu oran ağları | Açık veriyle kontrollü oran sınıflandırıcısı | Yüksek |
| 4 | Jet etiketleme, farklı fon örnekleri | SPA-Net ve 150 ağaçlı BDT | Yayımlanmış özgün BDT ve gerçek karar yolları | **Çok yüksek** |
| 5 | CP açısının periyodik temsili | 6 × 100 nöronlu DNN | Öğrenme hedefi ve çıktı toplama kuralı | Orta |
| 6 | b-jet konum ve sayı bilgisi | Klasik DNN, otoenkoder ve kuantum devresi | Yeniden eğitim, bilgi çıkarma ve koşullu hata analizi | Yüksek |
| 7 | Histogram üzerinden geri yayılım | SANNT, belirsizlik duyarlı sinir ağı eğitimi | Eğitim kuralının kontrollü matematiksel analizi | Orta |
| 8 | Higgs üretim kanallarının ayrımı | 128–256 nöronlu katmanlar içeren DNN | Yayımlanmış model kategorilerinin analizi | Orta-düşük |
| 9 | Fiziksel yoğunluk ve bağımsız sınıflandırıcılar | 500 ağlık topluluk, ağ başına yaklaşık 4 milyon parametre | Özgün oran birleştirme formülünün analizi | Orta |
| 10 | Çözünürlüğe göre eğitim ağırlığı | BDT | Öğrenme hedefinin bilgi içeriğiyle karşılaştırılması | Orta-düşük |

Yakınlık değerlendirmesi yeni belirttiğin öğrenilmiş model davranışını inceleme tercihine göredir. Bilimsel değer ve projenin özgünlüğü henüz kesinleşmiş değildir. Özellikle aday 4'te büyük SPA-Net mimarisi ile mevcut araştırma sorusunun odaklandığı daha küçük BDT'yi ayrı tutacağız.

**Hesaplama varsayımı.** Aşağıdaki süreler 4 CPU çekirdeği ve 8 GB RAM varsayımıyla, indirme ve kurulum hariç araştırma hesaplamalarının yaklaşık büyüklüğünü gösterir. Donanımını ölçmüş değilim. Bunlar proje süresi veya gerçekleştirilmiş deney sonucu değildir.

---

## Aday 1 — Higgs olaylarının dönme simetrisini model gerçekten öğrenmiş mi?

**Çalışma.** Giles Chatham Strong, *On the impact of selected modern deep-learning techniques to the performance and celerity of classification models in an experimental high-energy physics use case* (2020). [Makale](https://arxiv.org/abs/2002.01427)

### Fizik problemi ve model

LHC'de Higgs bozunumlarından gelen sinyal olaylarını büyük miktardaki fon olayından ayırmak istiyoruz. HiggsML, ATLAS koşullarına göre simüle edilmiş Higgs → ττ ve fon olaylarından oluşan tablosal bir sınıflandırma veri kümesidir. Model parçacıkların momentumları, yönleri, eksik enine momentum ve türetilmiş değişkenleri kullanarak olayın sinyale benzeme derecesini hesaplar.

Çalışmanın başlangıç ağı dört adet 100 nöronlu tam bağlantılı katman içerir. Ayrıca on ağdan oluşan model toplulukları incelenmiştir. Model mimarileri, aktivasyonlar, veri artırma ve çıkarım teknikleri karşılaştırılmıştır.

### Dikkat çekici bulgu

[Bölüm 4.5.2–4.5.4, Şekil 6 ve Tablo 5](https://arxiv.org/pdf/2002.01427#page=23). Aynı olayı ışın ekseni çevresinde bütünüyle döndürmek, ideal simülasyonda fiziksel sınıfını değiştirmemeli. Yazarlar olay yönünü sabitleme ve rastgele dönüşlerle eğitim seçeneklerini araştırmışlar. Toplu AMS başarımı sırasıyla yaklaşık 3,76 ve 3,79 çıkmış. Çıkarımda iki azimut yönü ve dört yansıma kombinasyonu olmak üzere sekiz tahminin ortalaması kullanılmış.

İki dönme açısına dayalı ortalama, 180 derece dönme altında cebirsel olarak değişmez. Keyfi açılara karşı aynı özellik garanti edilmez. İyi bir toplam AMS değeri de tek tek olayların karar kararlılığını göstermez.

### Araştırma sorumuz

**Ağ, simetrisini fiziksel girdilerin göreli geometrisinden mi öğreniyor? Yoksa belirli referans yönlerine bağımlı kalıyor ve bu bağımlılık sekizli tahmin ortalamasının dışında görünür hale mi geliyor?**

Aynı test olayının bütün enine momentum vektörlerini birlikte 16 açıya döndürelim. Eksik momentum da aynı dönüşe tabi tutulacak. Birbirine göre açılar ve fiziksel sınıf sabit kalacak. Dönüşte değişmesi gereken türetilmiş girdiler yeniden hesaplanacak.

Sabit ağda skor aralığını, sınıf kararının değişme oranını ve seçilen Higgs olaylarının ağırlıklı verimini ölçelim. 180 derece kontrolü, tüm olayların kanonik hizalanması ve daha sık açısal ortalama karşılaştırılacak. Eğer sorun yalnız karar eşiğine yakın örneklerden geliyorsa, aynı skor marjına sahip olayları karşılaştırınca farkın çoğu kaybolmalı. Ağ gerçekten yön bağımlıysa, eşikten uzak olayların skorları ve bazı ara katmanları da döndürmeyle değişebilir.

### Yapılabilirlik ve olası katkı

- [Açık veri, CERN Open Data 328](https://opendata.cern.ch/record/328) — 818.238 etiketli simülasyon olayı, CC0, kayıt yaklaşık 187 MiB. Sıkıştırılmış CSV indirme yolu da kodda yer alıyor.
- [Yazarın eğitim kodu](https://github.com/GilesStrong/HiggsML_Lumin). Özgün eğitilmiş ağ ağırlıkları doğrulanmadı.
- Pilot 10 bin olay. Tam inceleme için 100 bin eğitim, 30 bin doğrulama ve 60 bin test olayı, üç eğitim tohumu. 2 × 32 nöronlu ağla başlayıp kaynak mimarisine yaklaşılabilir. Küçük ağ için 1–3 GB RAM ve yaklaşık 0,5–3 saat.
- Aynı olayın dönüşleri aynı eğitim/test bölümünde tutulacak. Eşlenik bootstrap ve bağımsız eğitim tohumlarıyla belirsizlik ölçülecek.

Önceki [HiggsML simetri yaklaşımı](https://proceedings.mlr.press/v42/meli14.pdf#page=7) ve makalenin kendi toplu metrik karşılaştırmaları mevcut. Potansiyel farkımız, sabit bir modelde **aynı fiziksel olayın keyfi açılardaki karar değişimini ve bunun iç temsille ilişkisini** incelemek. Doğrudan yayımlanmış ağ iddiası için onun ağırlıkları veya doğrulanmış yeniden üretimi gerekir.

**Değerlendirme.** Fiziksel olarak geçerli bir girdiyi kontrollü değiştirebilmemiz çok büyük avantaj. Sinir ağı incelemek isteyen biri için en uygun adaylardan biri.

---

## Aday 2 — Jet enerji eşiğinin modelin gördüğü olay yapısını bozması

**Çalışma.** Benato ve diğerleri, *FAIR Universe HiggsML Uncertainty Dataset and Competition* (2024 ön baskısı). [Makale](https://arxiv.org/abs/2410.02867)

### Fizik problemi ve model

Higgs sinyalinin miktarı ölçülürken dedektördeki enerji ölçümünün ve fon süreçlerinin belirsizliği önemlidir. Bir jetin ölçülen enerjisi değişirse olayın sınıflandırıcı skoru ve hangi olayların analize girdiği de değişebilir. FAIR Universe, bu tür sistematik belirsizliklerle ML modeli ve istatistiksel çıkarımı birlikte sınamak için hazırlanmış geniş bir simülasyon veri kümesidir.

28 özellikli, 280 milyon olaylı tablosal veri içerir. Yarışma tek bir sabit ağ mimarisini zorunlu kılmaz. Başlangıç sınıflandırıcıları ve veri işleme yazılımı yayımlanmıştır.

### Dikkat çekici bulgu

[Ek D.4 ve Tablo 3](https://arxiv.org/pdf/2410.02867#page=28). Veri bütün jetlerin sayısını tutar fakat yalnız en yüksek ve ikinci en yüksek momentumlu jetlerin ayrıntıları kaydedilir. Jetler için yüksek enine momentum eşiği 26 GeV'dir.

[Sabit sürümdeki işlem kodunda](https://github.com/FAIR-Universe/FAIR_Universe_dataset/blob/01160f0a9859098375529241252a9e66cc4589c6/hep_challenge/systematics.py#L473-L502), ikinci jet eşik altında kalınca ayrıntıları eksik değerle değiştirilir ve jet sayısı bir azaltılır. Ancak üçüncü ve sonraki jetler de ikinci jetten daha düşük momentuma sahiptir. Tekdüze enerji ölçeklemesi altında ikinci jet eşikten geçemiyorsa onlar da geçemez. Üç jetli bir olayın sayısı iki olarak kalabilirken ikinci jet bilgisi geçersiz olabilir. [Türemiş özellik kodu](https://github.com/FAIR-Universe/FAIR_Universe_dataset/blob/01160f0a9859098375529241252a9e66cc4589c6/hep_challenge/derived_quantities.py#L148-L163) iki jet olduğu bilgisini açı hesabında kullanır.

Önceki taramadaki 1.000 olaylık açık veri örneğini kontrol ederken bu durumla uyumlu üç kayıt belirlenmişti. Bu küçük girdi kontrolü modelin etkilendiğini kanıtlamaz. Bu rapor hazırlanırken ana daldaki ilgili azaltma ve açı maskesi işlemleri de yeniden okunmuştur.

### Araştırma sorumuz

**Jetlerin fiziksel açı ilişkisini öğrenmesi beklenen sınıflandırıcı, birbiriyle çelişen çokluk ve eksik değer temsilini kullanıyor mu? Bu durum enerji ölçeği değiştiğinde yapay bir karar kayması yaratıyor mu?**

Nominal olaylarla sığ bir ağaç topluluğu veya sinir ağı eğitiriz. Testte aynı model, aynı olay ve aynı jet enerji ölçeği kullanılır. Yalnız ikinci jetin geçerli olup olmadığını belirleyen maske değiştirilir. N≤2 olan ve iki jet bilgisi de geçerli olan alt gruplar negatif kontroldür. Skor ve karar farkı yalnız çelişkili olaylarda yoğunlaşıyorsa temsilin etkisi desteklenir. Model bu girdiye duyarsızsa fark küçük kalmalıdır. Sabit bir BDT kullanırsak yaprağa giden karar yollarını da görebiliriz.

### Yapılabilirlik ve olası katkı

- [129 KB örnek Parquet](https://github.com/FAIR-Universe/FAIR_Universe_dataset/blob/01160f0a9859098375529241252a9e66cc4589c6/sample_data/FAIR_Universe_HiggsML_data.parquet), ilk girdi denetimi için yeterli.
- [Tam veri](https://zenodo.org/records/15131565), yaklaşık 15,1 GB ZIP, makale Parquet için 16 GB bildiriyor. İndirme ve çıkarma için yaklaşık 40 GB boş disk ayırmak gerekir. Lisansın tam koşulları uygulamadan önce okunmalı.
- Pilot 100 bin, ana inceleme 1–3 milyon olay. Parça parça okuma ile 3–6 GB RAM ve yaklaşık 1–4 saat.
- Sürümü, eşiği ve model eğitim/test ayrımını sabitle. Eşlenik olaylarla JES (jet enerji ölçeği) yanıtını ve seçim farkını ölç.

[Issue 105](https://github.com/FAIR-Universe/HEP-Challenge/issues/105) ve [PR 119](https://github.com/FAIR-Universe/HEP-Challenge/pull/119) eşik altında jetlerle ilgili önceki çalışmalardır. Tarama notlarında bunlar değerlendirilmiştir. Buradaki fark, kaydedilmeyen jetlerin sayım/maske uyuşmazlığının modelin sistematik yanıtıyla bağlantısını sınamak. İlişki güncel iş akışında ortadan kalkmışsa eski sürüme ait bir gözlem olarak kalır.

**Değerlendirme.** Somut kod dayanağı çok iyi. Ancak araştırmanın ağırlık merkezi veri temsili ve modelin buna tepkisidir. İç ağ davranışının incelenmesi için kontrollü modeli ayrıca kurmamız gerekir.

---

## Aday 3 — Model fiziksel üreteç farkını dedektör hatasıyla karıştırıyor mu?

**Çalışma.** Jay Chan ve Benjamin Nachman, *Unbinned Profiled Unfolding* (2023). [Makale](https://arxiv.org/abs/2302.05390)

### Fizik problemi ve model

Dedektörde ölçülen bir parçacık dağılımı gerçek fiziksel dağılımdan farklıdır. Unfolding, ölçüm ve çözünürlük etkilerini hesaba katarak gerçek dağılımı tahmin etme yöntemidir. Bu çalışma Higgs → γγ ve en az iki jet içeren olaylarda fiziksel dağılım ile dedektörün foton enerji çözünürlüğünü birlikte tahmin ediyor.

ML ağları olasılık yoğunluklarının oranlarını öğrenmek ve simülasyon olaylarını uygun şekilde yeniden ağırlıklandırmak için kullanılıyor. Ağlar küçük, üç gizli katmanlı ve 50 nöronlu. Ancak çok sayıda olay ve ağ eğitiminin birlikte kullanılması nedeniyle bütün notebook'un yayımlanmış yeniden üretim süresi A100 GPU ile yaklaşık 13 saat.

### Dikkat çekici bulgu

[Şekil 3–4 ve fizikle ilgili uygulama](https://arxiv.org/pdf/2302.05390#page=4). Yazarlar iki fotonun enine momentum dağılımının foton çözünürlüğü değişimine görece duyarsız, iki fotonun invariant kütlesinin ise daha duyarlı olduğunu gösteriyorlar.

MadGraph ve Powheg farklı fiziksel simülasyon üreteçleridir. Powheg için gerçek çözünürlük çarpanı 1,2 iken ortak uyumda 1,19 ± 0,007 bulunmuş. Bu sonuç tek başına modelin başarısız olduğunu göstermiyor. Fakat üreteç farkı ile çözünürlük farkının modelin öğrendiği temsilde birbirine ne kadar benzediği ayrı bir sorudur.

### Araştırma sorumuz

**Modelin dedektör çözünürlüğünü ayırt etmek için öğrendiği özellikler, dedektör çözünürlüğü aynı tutulduğunda üreteç değişimine de tepki veriyor mu?**

MadGraph'ın 1,0 ve 1,2 çözünürlük örneklerinden iki sınıflı hafif bir model eğitelim. Girdiler gerçek diphoton pT, ölçülen diphoton pT ve ölçülen kütle. Sonra aynı çözünürlükteki MadGraph 1,2 ve Powheg 1,2 örneklerini modele gösterelim. Her ikisini aynı gerçek pT dağılımına standardize edeceğiz.

Skor farkını, modelin MadGraph 1,0'dan 1,2'ye geçişte gösterdiği tipik değişime oranlayalım. Gerçek pT eşleme sonrası fark sıfıra yaklaşırsa, temelde olay bileşimi etkisiyle uyumlu. Fark devam eder ve kütle bilgisini çıkarınca küçülürse modelin kütleye bağlı temsilinin farklı üreteçlere taşındığına dair kanıt artar. Kütle çıkarma sonucu tek başına fiziksel nedeni veya nedenselliği ispatlamaz.

### Yapılabilirlik ve olası katkı

- [Zenodo veri dosyaları](https://zenodo.org/records/7553271). Gerekli üç NPZ yaklaşık 58 MB. Yazarın değişken çözünürlükle eğitim dosyası ayrıca 10,2 MB.
- [Jupyter notebook](https://github.com/jaychan-hep/UnbinnedProfiledUnfolding/blob/main/UnbinnedProfiledUnfolding.ipynb), fizik veri dizilerini ve ağ tanımlarını içeriyor. Sabit çözünürlük doğrulamasında 919.849, Powheg karşılaştırmasında 92.328 olay kaydı kullanılıyor. Özgün eğitilmiş parametreler doğrulanmadı.
- Pilot sınıf başına 10 bin. Ana inceleme 150 biner MadGraph ve en çok yaklaşık 92 bin Powheg olayı, küçük histogram ağaçları veya MLP. Yaklaşık 10–60 dakika ve 2 GB altı RAM.
- Özgün yöntemle daha doğrudan ilişki kurmak istersek notebook'taki küçük W1 oran ağını indirilebilir verilerle yeniden eğitmeyi deneriz. Eğitim maliyetini yerel pilot ile ölçeriz.

[ATLAS'ın gerçek düzeyde yeniden ağırlıklandırma ve unfolding kontrolü](https://arxiv.org/pdf/2507.09582#page=7) ile [çözünürlük profillemesi](https://arxiv.org/html/2512.07074v1) ilgili karşılaştırmalardır. Bizim dar farkımız, aynı çözünürlükte üretecin model tarafından öğrenilen çözünürlük gösterimine yaptığı katkıyı eşlenik koşullarda ölçmek.

**Değerlendirme.** Fizik ile ML'nin birbirine en güzel bağlandığı adaylardan biri. Küçük ağ yapısına rağmen öğrendiği fiziksel bilginin niteliği önemli. Hafif düzenek özgün UPU sonucunun tamamını yeniden üretmez.

---

## Aday 4 — Üçlü Higgs çalışmasındaki etiketleyici farklı fon olaylarında neden değişiyor?

**Çalışma.** Li ve diğerleri, *Reconstruction of boosted and resolved multi-Higgs-boson events with symmetry-preserving attention networks* (2024 ön baskısı). [Makale](https://arxiv.org/abs/2412.03819)

### Fizik problemi ve model

Üç Higgs üretimi, Higgs alanının kendi kendine etkileşimlerini incelemek için önemlidir. Her Higgs'i iki b kuarkına bozunan bir parçacık olarak düşünürsek detektörde çok sayıda jet içeren karmaşık bir olay ortaya çıkar. Yüksek momentumlu Higgs'in iki b kuarkı tek geniş jet içinde de birleşebilir. Modelin görevi jetleri doğru Higgs adaylarına atamak ve birleşmiş jetleri tanımaktır.

Makalenin gelişmiş modeli SPA-Net (Symmetry-Preserving Attention Network). Girdiler arasındaki ilişkileri ve eşdeğer parçacık atamalarını işleyen bir attention mimarisi. [Tablo 2](https://arxiv.org/pdf/2412.03819#page=14) HHH birleşik model için 64 boyutlu gizli temsil, sekiz merkezi kodlayıcı, altı dal kodlayıcısı, sekiz attention başlığı ve 500 eğitim devri bildiriyor. Kesin parametre sayısını doğrulamadım. Araştırmacılar karşılaştırma amacıyla geniş jetleri ayırt eden ayrı bir BDT de eğitiyorlar.

### Dikkat çekici bulgu

[Şekil 5 ve §5.2](https://arxiv.org/pdf/2412.03819#page=15). BDT için 0,911348 skor eşiğinde yaklaşık %38 sinyal verimi ve %2 fon yanlış kabulü raporlanıyor. [Eğitim notebook'u](https://github.com/ucsd-hep-ex/hhh/blob/main/notebooks/train_bdt_baseline/hhh_qcd_bdt.ipynb) daha ayrıntılı bilgi içeriyor. HHH örneğinden 693.222 geçerli geniş jet ve bunların 164.601 gerçek Higgs ile eşleşmiş olanı, ayrıca QCD örneğinden 24.927 jet kullanılmış.

Etiketleme ve birleştirme kodundan çıkan aritmetik, 553.548 negatif jetin 528.621'inin HHH olaylarındaki eşleşmemiş jetlerden geldiğini gösteriyor. Yaklaşık %95,5 oranında bir bileşim. Bu sayılar eğitim havuzuna ait, doğrulama veya test oranlarını ölçmüş değiliz. %2 toplam yanlış kabulün ayrı bir saf QCD test örneğinde de aynı olması zorunlu değil.

### Araştırma sorumuz

**Özgün BDT, HHH olayındaki eşleşmemiş jetleri ve yalnız QCD süreçlerinden gelen jetleri aynı biçimde mi sınıflandırıyor? Farklı davranıyorsa hangi girdiler ve karar yolları bunu açıklıyor?**

Yayımlanmış dondurulmuş BDT ile iki test örneğine aynı eşiği uygulayacağız. pT ve jet kütlesi ortak dağılımlarına standardize etmeden önce ve sonra yanlış kabul oranlarını ölçeceğiz. Kinematik bileşim açıklaması doğruysa fark önemli ölçüde küçülmeli. Fark devam ederse parçacık çokluğu, yumuşatılmış jet kütlesi, τ21 ve τ32 gibi jet alt yapı bilgileri ve eşleştirme tanımı takip edilecek.

Bu adayın büyük avantajı ağacı gerçekten görebiliyor olmamız. Her jet için hangi dallardan geçtiğini, ağaçların toplam karar skoruna yaptığı katkıyı ve farklı fiziksel alt gruplarda hangi kararların değiştiğini inceleyebiliriz. Girdi korelasyonlarını koruyan karşılaştırmalar kullanılacak. Hazır bir SHAP grafiği tek başına neden ispatı sayılmayacak.

### Yapılabilirlik ve olası katkı

- [Özgün eğitilmiş modelin JSON dosyası](https://github.com/ucsd-hep-ex/hhh/blob/main/models/bdt_trained_on_hhh_qcd.json) yaklaşık 589 KB. Bu rapor için dosya okunup yapısı kontrol edildi. **150 karar ağacı, en fazla 5 derinlik, toplam 8.990 ağaç düğümü ve 9 girdi.**
- [Açık test verisi](https://zenodo.org/records/14277439). qcd_testing.h5 18 MB, hhh_mh125_testing.h5 32,2 MB. Eğitim gerektirmiyor. [Özgün test notebook'u](https://github.com/ucsd-hep-ex/hhh/blob/main/notebooks/predict_with_chi2_bdt_baseline/qcd.ipynb).
- Pilot her kaynaktan 2 bin olay, ardından tüm test. Yaklaşık 2 GB altı RAM, 5–30 dakika. qcd notebook'unda 25.509 olay × üç geniş jet yuvası var. Geçerlilik maskesi zorunlu. Gerçek negatif test jet sayısı ve eşiği geçen olay sayısı ancak veriyi okuyunca kesinleşir.
- Bağımsız gözlem birimi olay. Aynı olayın jetlerini bağımsız kabul etmek yerine olay bazlı bootstrap. 50'den az yanlış kabul veya çok zayıf ortak kinematik destek varsa ayrıntılı alt grup iddiasından vazgeçme.

Önceki [jet etiketleyici çalışması](https://arxiv.org/abs/1906.11005) kütle ve momentuma bağlı fon reddini zaten inceliyor. Buradaki fark, tam bu yayımlanmış BDT'nin eşiğinin negatif sınıf kökenine göre aktarılabilirliğini ve karar farklarını incelemek.

**Değerlendirme.** Doğrudan model davranışını inceleme hedefin açısından şu an en güçlü adayım. Ancak inceleyeceğimiz özgün model BDT. SPA-Net'in eğitilmiş checkpoint'leri açık depoda doğrulanmadı. İstersen daha sonra SPA-Net'te jet eşleştirme simetrisi veya attention davranışına ayrı bir soru geliştirebiliriz. Bu, mevcut BDT testinin devamı olarak değerlendirilmelidir.

---

## Aday 5 — Sinir ağının hedefindeki açı temsili fiziksel simetriyi bozuyor mu?

**Çalışma.** Richter-Was, Yerniyazov ve Was, *Pseudo-observables and Deep Neural Network for mixed CP H → ττ decays at LHC* (2024 ön baskısı). [Makale](https://arxiv.org/abs/2411.06216)

### Fizik problemi ve model

Higgs'in tau leptonlarına bozunması, Higgs'in CP özelliğini araştırmak için kullanılabilir. Tau bozunum ürünlerinin yön ve spin ilişkileri bu bilgiyi dolaylı olarak taşır. Çalışmadaki ağ, olay girdilerinden CP açısına bağlı ağırlıkları tahmin etmeye çalışıyor. Altı gizli katman, katman başına 100 nöron ve 51 sınıflı çıktı seçenekleri bulunuyor.

### Dikkat çekici bulgu

[Denklem 5–6, §4.1, Ek A ve §6.1](https://arxiv.org/pdf/2411.06216). Kullanılan α açısı 0 ile 2π arasında periyodik. α=0 ve α=2π aynı fiziksel durumu gösterse de iki ayrı sınıf olarak temsil ediliyorlar. Çalışmada toplam ağırlığın tepe konumunda bir sınıflık kayma da tartışılıyor. Yazarlar bu kaymayı eksik fiziksel bilgiyle ilişkilendiriyor.

### Araştırma sorumuz

**Ağ kusursuz öğrenmiş olsa dahi aynı fiziksel açıyı iki kere temsil etmek ve her olayın çıktılarını toplamı bir olacak şekilde normalize etmek, çok sayıda olaydan tahmin edilen CP açısını etkiliyor olabilir mi?**

Yayımlanan spin ağırlığı formülünden fiziksel olarak geçerli örnekler üretilebilir. Aynı fiziksel fazları kullanarak iki uç noktanın birden dahil edildiği ve yalnız birinin dahil edildiği çıktıları karşılaştırırız. Tek tek olayların fiziksel bilgisi sabit tutulacak. Çıktı tepesinin konumu ve toplam dağılımın harmonik bileşeni ölçülecek.

Önceki taramada kurulan varsayımsal ideal ağırlık hesabında bazı koşullarda yarım derece civarında ve faz başlangıcıyla yön değiştiren bir kayma görülmüştü. Bu, yayımlanan modelde ölçülmüş bir kayma değildir. Ayrıca makaledeki sınıf adımı yaklaşık 7,2 derecedir. Küçük analitik kayma, raporlanan bir sınıflık farkın tamamını açıklayamaz.

### Yapılabilirlik ve olası katkı

- Yayımlanmış denklem ve çıktı tanımı yeterli, özgün eğitim verisine veya ağırlıklara erişim gerekmiyor. Özgün eğitilmiş ağın iç temsilini inceleyebilmek için bunlara ayrıca ihtiyaç var.
- Önce ideal matematiksel çıktı, sonra küçük bir sınıflandırıcıyla öğrenilmiş çıktı etkisi ayrılabilir. NumPy, trigonometri, temel sınıflandırma bilgisi. Analitik test 1 GB altı RAM ve yaklaşık 5–30 dakika.
- 21 ve 51 sınıf, farklı faz başlangıçları, aynı olaylarda uçların birleştirilmesi, farklı örnek sayıları ve eşlenik tekrarlar.

[2001.00455 numaralı önceki yöntem çalışması](https://arxiv.org/pdf/2001.00455#page=8) dairesel hata ve sınıfları inceliyor. Olası yenilik, çift sayılan açının olaylar birleştirildiğinde ürettiği faz bağımlılığı ve bunun ayrıştırılması. Gerçek ağın çıktı toplama işleminde uçları zaten düzelttiği ortaya çıkarsa özgün modele ilişkin varsayımı bırakırız.

**Değerlendirme.** Fiziksel açı simetrisinden doğan ince bir ML sorusu. Öncelikli çalışma matematiksel hedefin incelenmesi. Ağın kendisini inceleme tercihin açısından ikinci grupta.

---

## Aday 6 — Model b-jet sayısını mı öğreniyor, doğru jetleri mi tanıyor?

**Çalışma.** Belis ve diğerleri, *Guided Quantum Compression for High Dimensional Data Classification* (2024 ön baskısı). [Makale](https://arxiv.org/abs/2402.09524)

### Fizik problemi ve model

Bir Higgs'in üst kuark çiftiyle birlikte üretilmesi ve iki b kuarkına bozunması önemli bir üretim kanalıdır. Fon olayları da benzer jetler içerebilir. Bu yüzden yalnız çok sayıda jet bulunması sinyalin kesin işareti değildir.

Çalışma klasik ağları, otoenkoder ile boyut indirgemeyi ve kuantum devre tabanlı sınıflandırma yöntemini karşılaştırır. Girdiler yedi jet yuvasına ait özellikler ve diğer olay kinematiğidir. Ayrıntılı otoenkoderin katmanları 67→64→44→32→24→16 boyutlarını izler. Çalışma, klasik sınıflandırmada 67→16→1 gibi daha sığ bir ağla da benzer sonuç bildirmiştir.

### Dikkat çekici bulgu

[Tablo 1 ve Ek A–B](https://arxiv.org/pdf/2402.09524). Klasik sınıflandırıcının AUC değeri 60 kinematik özellikle 0,699 ± 0,004; yedi b-etiket bilgisi eklenince 0,734 ± 0,002. Kuantum sıkıştırma yönteminde de etiket bilgisi katkı sağlıyor. Makalede yedi bilgi birlikte çıkarılıyor.

Fakat hangi jetin b-etiketi taşıdığını bilmenin mi yoksa sadece b-etiketi toplamını bilmenin mi bu iyileşmeye neden olduğu ayrı biçimde ölçülebilir. Bu iki bilginin taşıdığı fiziksel anlam farklıdır.

### Araştırma sorumuz

**Modelin b-etiketlerden kazandığı ayrım gücü, olayın toplam b-jet sayısıyla açıklanabilir mi? Etiketlerin belirli jet kinematikleriyle eşleşmesi de bağımsız bir bilgi kaynağı mı?**

Aynı eğitim/test bölmesi ve eşit ağ kapasitesiyle üç modeli kıyaslayalım. A yalnız kinematik özellikler, B kinematik ve tutulan jetlerdeki b-etiket toplamı, C kinematik ve her jetin ayrı b-etiketi. Eşit jet ve b-jet sayılarına sahip alt gruplarda C'nin B'ye üstünlüğünü ölçelim.

Toplam sayı yeterliyse B ile C arasındaki log-kayıp ve AUC farkı küçük kalmalı. C aynı toplamı taşıyan alt gruplarda da avantajlıysa kinematikle eşleşen etiket bilgisi katkı sağlıyor demektir. Bu bulguyu ara katmanlarda sayı ile etiket konumunu ne kadar ayırabildiğimiz, hata örnekleri ve geçerli jet yuvalarındaki etiket sırasının kontrollü yeniden kodlanmasıyla inceleyebiliriz. Yapay etiket sırası fiziksel bir çarpışma simülasyonu değildir.

### Yapılabilirlik ve olası katkı

- [Veri](https://zenodo.org/records/7267942) — ttHbb_raw_h5.tgz, 4,3 GB. Ham arşiv henüz yerelde açılmadı, lisansın tam metni kontrol edilmeli. Çıkarma için yaklaşık 25–35 GB boş disk varsayımı.
- [Özgün kod](https://github.com/CERN-QTI/gqc), [özellik işleme](https://github.com/CERN-QTI/gqc/blob/main/preprocessing/prepare_mlready_data.py). Jet b bilgisi işleme adımları bulunuyor. Eğitilmiş klasik veya kuantum model ağırlıkları doğrulanmadı.
- 5 bin pilot, dengeli 20 bin eğitim, 5 bin doğrulama, 50 bin bağımsız test, üç eğitim tohumu. Küçük klasik ağ ile yaklaşık 30–120 dakika, 3 GB RAM hedefi. Kuantum bilgisayar gerekmez.
- A ve C arasındaki temel kazanım yeniden üretilemezse yayımlanmış bulguyu açıklama iddiası kurmayacağız. Alt grup başına yeterli istatistik aranacak.

[2104.07692](https://arxiv.org/abs/2104.07692) yedi jet temsilini, [CMS çalışması 2407.10896](https://arxiv.org/abs/2407.10896) b-etiketleri ve jet permütasyonlarından yararlanan ayrımları inceliyor. Bizim farkımız aynı açık simülasyonda görünen yedi etikete ait **sayı ve konum bilgisinin katkısını kontrollü olarak ayırmak**. Bu konuda da daha yakın yayın olup olmadığı hipotez doğrulanırken yeniden incelenmeli.

**Değerlendirme.** İç temsil, özellik çıkarma ve rakip fiziksel açıklamalar açısından çok uygun bir sinir ağı projesi. Veri arşivinin boyutu ve klasik modelin yeniden eğitimi küçük bir başlangıç maliyeti yaratıyor.

---

## Aday 7 — Belirsizlik duyarlı ağ gerçekten doğru yönde mi öğreniyor?

**Çalışma.** CMS Collaboration, *Development of systematic uncertainty-aware neural network trainings for binned-likelihood analyses at the LHC* (2025). [Makale](https://arxiv.org/abs/2502.13047) · [Tam metin](https://lss.fnal.gov/archive/2025/pub/fermilab-pub-25-0103-cms.pdf)

### Fizik problemi ve model

Sinyal ve fon ayrımı çok başarılı olan bir sınıflandırıcı, dedektör ve simülasyon belirsizliklerine hassassa fiziksel parametreyi ölçmek için en iyi sınıflandırıcı olmayabilir. CMS, modelin eğitim hedefini doğrudan beklenen ölçüm belirsizliğiyle ilişkilendiren SANNT (systematic uncertainty-aware neural network training) yöntemlerini araştırıyor.

Ağın skorları histogram kutularına yerleştiriliyor ve istatistiksel çıkarım bu kutulardaki olay sayılarına dayanıyor. Kesikli kutuların türevleri standart geri yayılım için zorluk yaratıyor. Model eğitiminde bu işlem için yaklaşık bir türev tanımlanıyor. Yayımlanan iki boyutlu Gauss örneğinde 100 ReLU nöronlu bir gizli katman ve sigmoid çıkış var. CMS H→ττ uygulaması daha geniş analiz içeriyor.

### Dikkat çekici bulgu

[§3.1–3.2, Şekil 2 ve §4](https://lss.fnal.gov/archive/2025/pub/fermilab-pub-25-0103-cms.pdf). Yazarlar geri yayılımda içinde bulunulan kutunun merkezinde sıfır olan doğrusal bir kural öneriyor. Komşu kutuların girişimini azaltmayı amaçlıyor. Bu yaklaşık türevin beklenen gerçek kayıp türeviyle her koşulda aynı işarete sahip olup olmadığı ayrı bir soru.

### Araştırma sorumuz

**Modelin aldığı yaklaşık gradyan, fiziksel ölçüm belirsizliğini azaltmak yerine bazı koşullarda artıracak bir parametre güncellemesini önerebilir mi?**

Makalede verilen iki boyutlu normal dağılımları ve sekiz histogram kutusunu kullanırız. En küçük kontrollü modelde çıkış sigmoidinin yalnız ofsetini değiştiririz. Normal dağılım integralleriyle gerçek beklenen kutu sayılarını ve kaybın gerçek türevini hesaplayabiliriz. Yaklaşık türevle kıyaslarız.

Geri yayılım kuralının toplam olay sayısının türevini korumaması sapmayı açıklıyorsa toplam türevi sıfırlayan kontrol ile yanlış yön önerileri azalmalı. Fark sürerse kutu sınırındaki yaklaşık türev biçimi de rol oynuyor olabilir. Önceki taramadaki küçük varsayımsal hesapta bazı parametre noktalarında işaret zıtlığı görüldü. Bu, CMS'nin gerçek eğitiminde ölçülmüş bir hata değildir.

### Yapılabilirlik ve olası katkı

- Makaledeki Gauss dağılımları ve eğitim kuralı yeterli, deney verisi ve özgün ağ ağırlığı gerekmiyor.
- NumPy/SciPy ile 4, 8 ve 16 kutu, sistematik kayma açık/kapalı, 10 bin ve 100 bin olaylık kontroller, gerçek kayıp değişimi. Yaklaşık 5–45 dakika ve 1 GB altı RAM.
- Önce tam popülasyon hesabı, ardından sonlu örnek gürültüsü. Türev sıfıra çok yakınsa işaret yorumu yapılmaz. Çözünürlük artırıldığında fark yok oluyorsa sayısal hata sınırlandırılır.

[INFERNO](https://arxiv.org/abs/1806.04743), [2003.07186](https://arxiv.org/abs/2003.07186) ve [2203.05570](https://arxiv.org/abs/2203.05570) farklı yumuşak histogram/çıkarım duyarlı eğitim yöntemlerini içeriyor. Farkımız sabit ileri histogramı koruyarak CMS'nin yaklaşık geri yayılım kuralının yönünü kesin popülasyon türeviyle denetlemek.

**Değerlendirme.** Bir ML algoritmasının neden öğrendiğini anlamak bakımından çok ilginç. Öğrenilmiş katmanların fiziksel içeriği yerine eğitim mekanizmasını inceliyoruz. Matematiksel yönü ağır basıyor.

---

## Aday 8 — Higgs → μμ olaylarında jet alt yapısı hangi fiziksel bilgiyi kazandırıyor?

**Çalışma.** *Elaborating Higgs to dimuon decay from gluon fusion by decorrelation and jet substructure* (2025). [Makale](https://arxiv.org/html/2406.11961v2) · [Dergi](https://doi.org/10.1140/epjc/s10052-025-13988-3)

### Fizik problemi ve model

Higgs'in iki müona bozunması nadirdir. Higgs gluon birleşmesi (ggH) veya vektör bozon birleşmesi (VBF) gibi süreçlerle üretilebilir. Üretim biçimleri olayın jetlerinde farklı gözlenebilir izler bırakabilir. Çalışma olayları daha temiz sinyal kategorilerine ayırırken sınıflandırıcının iki müon kütle dağılımını gereksiz yere değiştirmesini engellemeye çalışıyor.

BDT ve sıradan sinir ağı ile kütle bağımlılığı azaltılmış DNN karşılaştırılıyor. Sıradan ağlarda 256, bağımlılığı azaltılan ağlarda 128 nöronlu katmanlar kullanılmış. İnceleme simülasyona dayanıyor.

### Dikkat çekici bulgu

[Şekil 6, Tablo 5 ve 6](https://arxiv.org/html/2406.11961v2). En yüksek skorlu %5 sinyal kategorisinde her iki model için yaklaşık 42,41 beklenen sinyal olayı bulunuyor. Jet alt yapısı özellikleri eklenince VBF payı %8,6'dan %1,4'e, beklenen fon sayısı 7.254'ten 5.933'e düşüyor. Yazarlar VBF payındaki tersine dönüşü ggH ayrımının gelişmesiyle ilişkilendiriyor.

### Araştırma sorumuz

**ggH ölçüm hassasiyetindeki olası kazanç daha az fon olayının seçilmesinden mi, yoksa VBF ile ggH'nin daha iyi ayrılmasından mı kaynaklanıyor?**

En yüksek skor kategorisini ve diğer kategorilerin toplamını iki Poisson sayım kutusu olarak ele alabiliriz. Bir modelin fon oranını ve diğerinin üretim bileşimini ayrı ayrı değiştirerek dört kontrollü düzenek kurarız. Beklenen ggH ölçüm bilgisi, VBF oranının ne kadar iyi bilindiğine göre ölçülür.

Fon sayısı belirleyiciyse üretim bileşimi sabitken de çoğu kazanç korunmalı. VBF ayrımı belirleyiciyse özellikle VBF belirsizliği büyüdüğünde bileşim değişiminin katkısı artmalı. Önceki taramanın basit sayım modelindeki pilot hesaplar iki etkinin de katkı yapabileceğini gösterdi. Bu sayım modeli gerçek kütle uyumunun yerine geçmez.

### Yapılabilirlik ve olası katkı

- Makalenin Ek D tabloları yeterli. Olay başına eğitim girdileri ve özgün model ağırlıkları doğrulanmadığından ağın iç temsilini doğrudan inceleyemiyoruz.
- Hesaplama birkaç parametreli Fisher bilgi matrisine dayanır. NumPy ile saniyeler-dakikalar, 1 GB altı RAM. Yuvarlatılmış oranlara ve toplam uyuşmazlıklarına duyarlılık kontrolü gerekli. Beklenen olay sayıları MC örnek büyüklüğü değildir.
- [1306.0899](https://arxiv.org/abs/1306.0899) jet enerji profilleriyle Higgs üretim kanallarının ayrımını inceliyor. Bizim farkımız yayımlanmış iki ML kategorisi arasındaki bilgi kazancının fon ve üretim bileşimi etkilerine ayrılması.

**Değerlendirme.** Fiziksel anlamı kuvvetli bir çıktı analizi. Senin öğrenilmiş modelin iç çalışma mekanizmasını inceleme hedefin açısından diğer modellerden daha dolaylı.

---

## Aday 9 — Çok büyük ATLAS sisteminde doğru kalibre ağlar birlikte fizik dışı sonuç üretebilir mi?

**Çalışma.** ATLAS Collaboration, *An implementation of neural simulation-based inference for parameter estimation in ATLAS* (2025). [Makale](https://arxiv.org/abs/2412.01600) · [Eşlik eden fiziksel ölçüm](https://arxiv.org/abs/2412.01548)

### Fizik problemi ve model

Sanal Higgs bozunumlarının ZZ ve dört lepton son durumlarına etkisi inceleniyor. Higgs sinyali ve aynı son durumu veren fon süreçlerinin kuantum genlikleri girişim yapıyor. Bu nedenle olay yoğunluğu sinyal gücünün basit doğrusal fonksiyonu değil. ML ağları farklı fiziksel süreçlerin olasılık yoğunluğu oranlarını öğreniyor. Sonra bu oranlar fiziksel bir fonksiyonla birleştiriliyor ve gözlenen olaylardan parametre tahmin ediliyor.

Bu listedeki en büyük sistem. [§3.2](https://arxiv.org/pdf/2412.01600#page=10) her sınıflandırıcıda beş gizli katman ve katman başına 1.000 nöron bildiriyor. Yaklaşık 4 milyon parametre/ağ, bir toplulukta 500 ağ ve çalışmanın eğitimleri için yaklaşık 4.000 GPU-saat. Aynı topluluk yaklaşık milyarlarca parametre depolayabilir. Doğrudan tüm eğitim lisans dizüstüsü için makul görünmüyor.

### Dikkat çekici bulgu

[Denklem 12–13, §4.1–4.4 ve Şekil 1–2](https://arxiv.org/pdf/2412.01600#page=9). İki ayrı ağ topluluğu farklı oranları öğreniyor. Her oran için yeniden ağırlıklandırma ve kalibrasyon kontrolleri yapılıyor. Yazarlar birleşik oranı ve eğitim dışında kalan sinyal gücü değerlerini doğrulamayı da özellikle öneriyor.

Ayrı ağların doğruluk kontrollerini geçmeleri, iki tahminin ortak fiziksel uygunluğunu her olay için tek başına garanti eder mi? Kuantum girişimi nedeniyle bu soru önemlidir.

### Araştırma sorumuz

**İki sınıflandırıcı kendi başına iyi kalibre edilmiş görünürken farklı olay gruplarını birleştiriyor olabilir mi? Bu durum iki tahminin birlikte fizik dışı negatif yoğunluk vermesine yol açabilir mi?**

Sinyal ve fon genliklerinin karelerinin oranlarını, yayımlanan birleşim denkleminde kullanırız. t=√μ olmak üzere uygun ölçeklenmiş oranlarla yoğunluğun ilgili parçası

> F(t) = t² + (c − 1 − b)t + b

şeklindedir. b fon/sinyal ve c girişimli toplam/sinyal oranıdır. Gerçek fiziksel dağılımlar için negatiflik olmaması gerekir.

Fiziksel olarak geçerli dört basit olay grubu tanımlarız. Her birinde gerçek oranlar bilinir. İki sınıflandırıcının kendi kalibrasyonunu koruyan fakat farklı gruplama yapan çıktıları birleştiririz. Önceki taramada kurulmuş örnek, gerçek yoğunluk pozitifken ayrı ayrı kalibre skorların birleşiminde negatif değer oluşabileceğini matematiksel olarak gösteriyordu. Ortak skor çiftine göre gruplama yaparak bu etkiyi kontrol ederiz.

### Yapılabilirlik ve olası katkı

- Denklemler yeterli. Fiziksel sınırın incelenmesi NumPy ve ikinci derece denklemle yapılabilir. Yaklaşık dakikalar, 1 GB altı RAM. Monte Carlo örneklem dalgalanması ile tam analitik sonucu ayrı ölçeriz.
- ATLAS'ın kendi model ağırlıkları ve eşlenik olay skorlarına erişim doğrulanmadı. Açık yöntem örnekleriyle iki küçük ağ eğitilirse kontrollü örnek üzerinde öğrenilmiş davranış da incelenebilir, fakat bu özgün 500 ağlık topluluğun davranışını kanıtlamaz.
- [1910.12656](https://arxiv.org/abs/1910.12656) kalibrasyon tanımlarını, [2007.10356](https://arxiv.org/abs/2007.10356) fiziksel olarak pozitif parametrizasyonu zaten inceliyor. Burada özel fark iki ayrı oranla kurulmuş girişimli yoğunluk denkleminde, tekil kalibrasyonun yetersiz kalabildiği alanı ve ortak kontrolün bilgi kaybını ölçmek.

**Değerlendirme.** Çok büyük model içeren, fizik ve ML'nin güçlü biçimde birleştiği bir çalışma. Şu anki uygulanabilir proje ise matematiksel oran birleştirme mekanizması. Büyük ağın milyonlarca öğrenilmiş parametresi üzerinden doğrudan yorumlanabilirlik çalışması yapmak için gerekli erişim doğrulanmış değil.

---

## Aday 10 — CMS'nin eğitim ağırlığı olayları gerçekten en bilgilendirici biçimde mi sıralıyor?

**Çalışma.** CMS, iki foton bozunumu analizi, [CMS-PAS-HIG-12-015](https://cds.cern.ch/record/1460419/files/HIG-12-015-pas.pdf#page=9) (2012) ve [Observation of the diphoton decay of the Higgs boson and measurement of its properties](https://arxiv.org/abs/1407.0558) (2014).

### Fizik problemi ve model

Higgs → γγ analizinde iki fotonun enerjileri ve yönlerinden invariant kütle hesaplanır. Çarpışmanın gerçekleştiği noktanın (vertex) doğru belirlenememesi, foton yönünün ve dolayısıyla kütlenin çözünürlüğünü kötüleştirebilir. Olaylar aynı fiziksel Higgs bozunumundan gelse bile ölçüme taşıdıkları bilgi farklı olabilir.

CMS, foton kimliği, kinematik özellikler, doğru/yanlış vertex durumlarındaki tahmini kütle çözünürlükleri ve doğru vertex olasılığından bir BDT skoru oluşturur. Eğitimde iyi çözünürlüklü sinyal olaylarına daha fazla ağırlık verilir.

### Dikkat çekici bulgu

[2012 CMS notu, Denklem 2–3](https://cds.cern.ch/record/1460419/files/HIG-12-015-pas.pdf#page=9). Doğru vertex olasılığı p, doğru vertex çözünürlüğü a ve yanlış vertex çözünürlüğü b olduğunda sinyal eğitim ağırlığı p/a + (1−p)/b biçiminde. [2014 makalesi](https://arxiv.org/pdf/1407.0558#page=16) bu çözünürlük ve vertex girdilerinin sınıflandırıcıda kullanılmasını açıklıyor.

### Araştırma sorumuz

**Bu eğitim ağırlığı, iki farklı vertex olasılığı ve çözünürlüğüne sahip olayları hangi koşullarda ölçüme taşıdıkları bilgiyle ters sıralıyor?**

Doğru ve yanlış vertex durumlarını aynı merkezli iki Gauss ile modelleyelim. Fon düz ve biliniyor, başlangıçtaki sinyal/fon miktarı eşit olsun. Ağırlık, iki Gauss karışımının tepe yüksekliğiyle orantılıdır. Küçük sinyalin ölçüm bilgisi ise karışımın karesinin kütle üzerindeki integraline bağlıdır. Bu iki niceliğin sıralaması aynı olmak zorunda değildir.

Önceki taramada kurulmuş örnekte (p,a,v)=(0,65; 1; 2) ve (0,90; 1,2; 2), b²=a²+v² bağıntısı kullanıldığında ilk ağırlık daha büyük, ikinci ölçüm bilgisi daha büyük çıkıyor. Genişlikler aynı ölçek birimindedir. Bu, ideal karışım modelinin analitik sonucudur. CMS olaylarına ait ölçülmüş bir ters sıralama oranı değildir. Yanlış vertex kaynaklı ek çözünürlük v sıfır olduğunda iki sıralama aynı olmalı. Sonlu kütle penceresi ve eğimli fon varsayımlarıyla sınırları araştırabiliriz.

### Yapılabilirlik ve olası katkı

- Yayımlanmış eğitim ağırlığı formülü yeterli. Modelin parametreleri veya deneysel olaylar mevcut test için gerekmiyor. Özgün eğitilmiş BDT'nin kararlarına erişim doğrulanmadı.
- NumPy/SciPy ve Gauss dağılımı integralleri, yaklaşık 100 bin parametre çifti. Dakikalar ve 1 GB altı RAM. Gözlenebilir çıktı ters sıralama bölgesi ve göreli bilgi farkı.
- [Optimal event selection and categorization in high energy physics](https://arxiv.org/abs/1911.12299) gibi çalışmalar genel anlamlılık optimizasyonunu inceliyor. Buradaki olası fark yayımlanmış CMS vertex-karışımı eğitim ağırlığına özgü sıralama sınırı ve karışımın çapraz teriminin etkisi.

**Değerlendirme.** Fiziksel olarak kolay anlaşılabilir ve matematiksel olarak çok temiz bir soru. Eğitim hedefini inceliyoruz. Öğrenilmiş modelin iç kararını çözümlemek temel araştırma biçimi olacaksa daha düşük öncelikli.

---

## 3. Benim konu seçimi önerim

Senin özellikle modelin içerisinde bulunan karar mekanizmasını anlamak isteyişini dikkate alarak sıralamayı güncelliyorum.

### İlk inceleme grubu

| Aday | Neden öncelikli? | İlk doğrulama |
|---|---|---|
| **4** | Makaleye ait eğitilmiş model elimizde. Belirli bir çalışma eşiği ve açık test verisi var. Kararın hangi ağaçlardan geldiğini doğrudan çözebiliriz. | Modeli yükleyip özgün eşikte iki fon kaynağının sonuçlarını çıkar. |
| **1** | Fiziksel simetri, bir sinir ağının kararına ve iç temsiline müdahale ederken sağlam kontrol sağlar. | Küçük MLP ile aynı olayın 16 dönüşündeki skor dağılımını ölç. |
| **3** | Fiziksel üreteç etkisi ile dedektör etkisinin öğrenilmiş ayrımını inceleyebiliriz. Veri hafif ve özgün yöntem kodu açık. | Eşit gerçek pT aralıklarında çözünürlük sınıflandırıcısını karşılaştır. |
| **6** | Girdi bilgisinin hangi kısmının gerçekten ayrım gücü taşıdığını ve ağın bu bilgiyi nasıl kodladığını araştırabiliriz. | A, B, C modellerinde eşit koşullarda farkı ölç. |

2 numara, somut veri temsili problemi nedeniyle güçlü bir yedek. 5, 7 ve 9 numaralar, matematiksel çalışma yapmaya daha istekli olduğunda öne çıkar. 8 ve 10 numaraların testleri daha çok model çıktısı ve eğitim hedefi düzeyinde gerçekleşir.

**Büyük model isteğin için.** 4 numaralı SPA-Net'in eğitilmiş modeli ve 9 numaralı ATLAS ağ topluluğunun ağırlıkları doğrulanırsa doğrudan daha büyük ağ incelemesine geçmek bilimsel olarak anlamlı olabilir. Şu anda mevcut araştırma soruları bunları doğrudan incelemeyi garanti etmiyor. 4 numaralı küçük BDT'de yapılacak ilk test, daha büyük jet atama modeline geçilmesini gerektiren bir araştırma sorusu da doğurabilir.

### Kararımızı nasıl vereceğiz?

Herhangi bir adayı seçmeden önce birincil metindeki kanıtı yeniden gözden geçirip minimal bir test yapmamızı öneriyorum. Bağımsız test örneği, geçerli fiziksel kontrol ve sonucun belirsizliği birlikte değerlendirilecek. Bir hipotez yanlış çıkarsa bu da sonuç olabilir. Ancak fark istatistiksel olarak belirsizse, model/veri doğrulanamıyorsa veya aynı soru aynı koşullarda zaten yanıtlandıysa adayın iddiasını daraltacağız ya da adayı bırakacağız.

Bu rapor bir literatür değerlendirmesi ve deney tasarımıdır. Önceki arşivdeki küçük analitik ve girdi kontrolleri dışında önerilen model deneylerini gerçekleştirmedim. Açık kaynak dosyaların ve makale metinlerinin varlığını, dört adayın ilgili kod depolarını ve 4 numaralı BDT'nin yapısını yeniden kontrol ettim. Tüm büyük veri arşivleri indirilip açılmış değildir. Kaynak taramalarında benzer çalışmalar değerlendirilmiş olsa da özgünlük kesin olarak ispatlanmış değildir.

**Sonuç.** İlk olarak 4 numarayı okumanı öneririm. Eğer bir sinir ağının katmanlarını doğrudan araştırmayı özellikle tercih ediyorsan 1 ve 6 numaraları, fiziksel sistematikler arası ayrımı ilginç buluyorsan 3 numarayı incele. Bunlardan hangisinin araştırma fikri seni daha fazla heyecanlandırdığı, tek başına model boyutundan daha iyi bir başlangıç ölçütü olacak.
