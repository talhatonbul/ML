# LHC araştırma havuzu

[GitHub Actions üzerinden başlat](https://github.com/talhatonbul/ML/actions/workflows/lhc-pool.yml) → **Run workflow** → **main** → değerleri seç → **Run workflow**.

GitHub Actions dakikası 02, 12, 22, 32, 42 ve 52 olan zamanlarda karma tarama için kontrol yapar. Başlangıçlar gecikebilir. İş akışı dosyası main üzerinde değiştiğinde de kontrol yapılır. Otomatik tarama için scan-request.txt içindeki UTC zaman damgasının 75 dakikadan yeni olması gerekir. Saatlik araştırma ajanı isteği yeniler. STOP, geçersiz tarih veya süresi dolan istek otomatik toplamayı engeller. Zamanlanmış testler yine çalışabilir. Elle başlatma bu koşuldan bağımsızdır.

Otomatik tur en fazla 50 yayın veya 10 dakika tarar. Test, kurulum ve kaydetme süresi eklenir. Aynı anda tek çalışma yürür. Yazılım ChatGPT çağırmaz. Ajan birden fazla turu incelerken son örneklemin yanında birikimli pool.json ve evidence.json dosyalarını kullanır.

| Girdi | Varsayılan | Anlamı |
|---|---|---|
| limit | 50 | Bir turda incelenecek en fazla yayın, 1–200 |
| minutes | 10 | Tarama süresi, 1–30 dakika |
| mode | mixed | Yeni ve mevcut yayınları dönüşümlü işle |
| pool | | Yalnız havuzdaki henüz işlenmemiş kayıtlar, ardından eksik PDF'ler |
| new | | Yalnız yeni yayın ara |

İlk sınıra gelince tarama durur. Kaynaklar tükenirse erken biter. Süreye GitHub kuyruğu, kurulum, test, dosya kaydı ve gönderim dahil değildir. Linux üzerinde zamanlayıcı bekleyen indirmeyi de keser. Diğer sistemlerde devam eden istek sürebilir. Arama API'leri 30'luk sonuç sayfaları döndürebilir. Limit, ham arama sonuçları yerine işlenen yayınlar içindir. Yeni kayıt sayısı daha az olabilir.

## Sonuçları okuma

- [pool.json](pool.json) kalıcı kaynak havuzu. Arama INSPIRE ve arXiv ile sınırlı. DOI veya arXiv eşleşen yeni sonuçlar atlanır.
- İlk başarılı turdan sonra **evidence.json** yayın başına erişim düzeyi, ipuçları, model, deney, veri seti ve ölçüt etiketleri ile konumları içerir. ArXiv PDF boyutu en fazla 12 MB, ilk 40 sayfa ve sayfa başına ilk 18.000 karakter işlenir. Sayılar PDF sayfasıdır. title ve abstract ilgili ipucunun metin kaynağıdır. Şekil ve tabloların metinsel işaretleri bulunur. Grafikler yorumlanmaz. Ham metin ve özel kararlar yayımlanmaz.
- **queue.json** son tur özeti ve ajan için örneklem. Önceki turlar Git geçmişinde kalır. Varsayılan 50 yayından 25'i seçilir. 10'a kadar hepsi, sonrasında en az 10, yaklaşık yarısı ve en çok 100 yayın seçilir. Yaklaşık %40 genel öncelik, %20 tek eksen, %15 çeşitlilik, %10 eksik bilgi, %15 alt üçte birlik gruptan rastgele denetim. Küçük sayılarda yuvarlama yapılır. Sıralama bilimsel kaliteyi ölçmez.
- Çalışmaları topics ve groups.models üzerinden karşılaştırın. question, access, behavior ve comparison eşleşen farklı ipucu sayılarını gösterir. coverage başlık için 0, özet için 1, PDF metni için 2. Eksik bilgi olumsuz kanıt sayılmaz. Özel değerlendirmeler havuza yazılmaz. sample fonksiyonunun missed girdisi yerel olarak gözden kaçan yayın URL'lerini alabilir. Otomatik öğrenme yapılmaz.

Hiç kayıt tamamlanmazsa önceki dosyalar korunur ve iş hata verir. Bazı PDF'ler alınamazsa daha sınırlı bilgiyle devam edilir. scan özeti ve pdf_count değerini kontrol edin. Yayınların erişilebilirliği, benzerliği ve açık sorular elle doğrulanmalıdır.

## Yerel kullanım

Python 3.10+ ve PDF için Poppler pdftotext gerekir. GitHub Actions bunları hazırlar. Yerelde GitHub'a kendiliğinden yükleme yapılmaz.

```sh
python -m unittest discover -s literature
python literature/smoke.py
python literature/collect.py --mode mixed --limit 50 --minutes 10
```
