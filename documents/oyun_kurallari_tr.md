# DECO-SWARM Oyun Kuralları

> 2 boyutlu Capture the Flag (bayrak kapmaca) oyununun kuralları. Kurallar DeepMind'ın FTW CTF oyununa (Jaderberg et al. 2018) dayanıyor. Makalede verilmeyen değerleri biz seçtik, bunlar aşağıda "bizim seçimimiz" diye işaretli.
> Sayılar `configs/` altındaki varsayılan değerler. Config değişirse oyun da değişir; bu belge `integration` branch'indeki koda göre yazıldı.
> Gözlem ve aksiyonların teknik tanımı (vektör düzeni, boyutlar): [`SIM_CONTRACT.md`](SIM_CONTRACT.md). Kararların gerekçeleri: [`new/entegrasyon_kararlari_tr.md`](new/entegrasyon_kararlari_tr.md).

---

## 1. Amaç

İki takım, kırmızı ve mavi, karşı takımın bayrağını alıp kendi üssüne getirmeye çalışır. Bayrağı kendi üssüne getirmek **1 sayı** (capture) kazandırır. Önce **3 sayıya** ulaşan takım kazanır. 180 saniye dolduğunda kimse 3'e ulaşmadıysa sayısı fazla olan kazanır, sayılar eşitse maç berabere biter.

## 2. Saha

| | Değer |
| :--- | :--- |
| Boyut | 60 m × 40 m. Orijin sol alt köşe, x sağa, y yukarı |
| Üsler | Daire, yarıçap 2.5 m. Kırmızı (6, 20), mavi (54, 20) |
| Bayraklar | Daire, yarıçap 0.9 m. Başlangıçta kendi üssünün ortasındaki direkte durur |
| Duvarlar | Dış sınır + haritaya göre iç duvarlar |
| Simetri | Haritalar 180° dönme simetrisine sahip. Yüklenirken kontrol ediliyor, simetrik değilse harita reddediliyor |

Haritalar (`configs/maps/`):
- `ctf_open`: iç duvar yok.
- `ctf_pillars`: 4 tane 5 × 7 m kutu ve ortada 8 m'lik dikey bir duvar.

## 3. Takımlar ve ajanlar

- Varsayılan **2v2** (`environment.episode.team_size`). Haritada takım başına 5 spawn noktası olduğu için en fazla 5v5 oynanabilir.
- Ajanlar sırası: `red_0, red_1, ..., blue_0, blue_1, ...`
- Her ajan bir daire: yarıçap **0.5 m**, en fazla hız **9 m/s**, dönüş hızı **200°/s**.
- Maç başında her takımın ajanları, kendi takımının spawn noktaları arasından **rastgele** yerleştirilir.

## 4. Zaman

- Fizik saniyede **60 tick** çalışır.
- Ajanlar her **6 tick'te bir** karar verir, yani saniyede **10 karar**. Seçilen aksiyon 6 tick boyunca uygulanır.
- Bir maç **1800 karar** = **180 saniye** sürer ya da bir takım 3 sayıya ulaşınca biter.

## 5. Aksiyonlar

Her karar adımında her ajan dört şey seçer (3 × 3 × 3 × 2 = 54 birleşim):

| Seçim | Seçenekler |
| :--- | :--- |
| İleri/geri | yok, ileri, geri |
| Yana adım | yok, sol, sağ |
| Dönüş | yok, sola (saat yönünün tersi), sağa |
| Ateş | hayır, evet |

- İleri ve yana adım aynı anda yapılabilir. Çapraz giderken hız normalize edilir, yani çapraz hareket daha hızlı değildir.
- Lazer kapalıyken (varsayılan) **ateş** hiçbir şey yapmaz.

## 6. Hareket ve çarpışma

- Duvara çarpan ajan durmaz, duvar boyunca **kayar**. Duvarın içine giremez.
- İki ajan üst üste gelirse eşit miktarda ikisi de geri itilir. Ajan-ajan ve ajan-duvar çakıştığında duvar kazanır.
- Bir ajan bir karar adımında duvara değerse bu `collided` olarak kaydedilir ve küçük bir ceza alır (bkz. 11).

## 7. Bayrak kuralları

**Dokunma:** Bir ajanın merkezi bayrağın merkezine **1.4 m**'den (ajan yarıçapı + bayrak yarıçapı) yakınsa ajan bayrağa dokunuyor sayılır. Sadece canlı ajanlar dokunabilir.

| Durum | Ne olur |
| :--- | :--- |
| Rakip bayrağına dokunmak (direkte ya da yerde) | Ajan bayrağı **alır** ve taşımaya başlar. Aynı anda birden fazla aday varsa bayrağa en yakın olan alır. Zaten bayrak taşıyan ajan ikinci bir bayrak alamaz. |
| Bayrak taşımak | Bayrak taşıyıcıyla birlikte hareket eder. |
| Kendi bayrağı yerdeyken ona dokunmak | Bayrak hemen kendi direğine **geri döner**. Aynı tick'te rakip de dokunuyorsa geri dönme kazanır. |
| Kendi bayrağı direkteyken ona dokunmak | Hiçbir şey olmaz. |
| Bayrak **15 saniye** yerde kalırsa | Kendiliğinden direğine döner (bizim seçimimiz). |

**Sayı (capture):** Rakip bayrağını taşıyan ajanın merkezi **kendi üssünün içine** girdiğinde sayı olur, ama sadece **kendi bayrağı direkteyse**. Kendi bayrağın çalınmışsa ya da yerdeyse sayı yapamazsın; önce kendi bayrağını geri getirmen gerekir. Sayı olunca takım +1 alır, taşınan bayrak rakibin direğine geri döner.

## 8. Lazer, vurulma ve respawn

> Lazer şu an **kapalı** (`agent.tagger.enabled: false`). İlk eğitim görevi rakipsiz (1v0) olduğu için gerekmiyor. Açmak için config'te `true` yapılır ya da viewer'da `--laser` kullanılır.

- Lazer ajanın baktığı yöne düz bir ışın atar. Menzil **12.5 m** (bizim seçimimiz).
- Işın, önündeki **en yakın canlı rakibi** vurur. **Duvarlar** ışını keser, kendi takım arkadaşları kesmez.
- **Tek isabet** yeterli, kalkan yok.
- Her atış, isabet olsun olmasın, **0.8 saniyelik** bekleme süresi başlatır (bizim seçimimiz). Bu süre dolmadan tekrar ateş edilemez.
- Bayrak taşıyan ajan da ateş edebilir. Sahanın belli bir bölgesinde ateş etme yasağı gibi bir kısıt yok.
- İki ajan aynı tick'te birbirini vurabilir; ikisi de oyundan çıkar.

**Vurulan ajan:**
1. Bayrak taşıyorsa bayrağı **olduğu yere düşürür**. Bayrak yerde kalır ve 7'deki kurallar geçerli olur.
2. **2.5 saniye** oyundan çıkar (bizim seçimimiz): hareket edemez, ateş edemez, bayrağa dokunamaz, ışınlarda görünmez, çarpışmaya katılmaz.
3. Süre dolunca **kendi sabit spawn noktasında** yeniden doğar: takımındaki i. ajan her zaman takımının i. spawn noktasına döner.
4. Doğduktan sonra koruma süresi yok.

## 9. Bir tick'in sırası

Her fizik tick'inde işler şu sırayla olur:
1. Lazer bekleme süreleri ve respawn sayaçları azalır, süresi dolanlar yeniden doğar (lazer açıksa).
2. Ajanlar hareket eder.
3. Çarpışmalar çözülür.
4. Ateş edenler ateş eder; vurulanlar bayrak düşürür ve oyundan çıkar (lazer açıksa).
5. Bayrak kuralları işler: taşınan bayrak taşıyıcıyı izler → geri dönme → alma → 15 s kuralı → sayı.

Bir karar adımı bu döngünün 6 kez tekrarıdır. Bu 6 tick'in herhangi birinde olan bir olay (alma, sayı, vurma…) o karar adımına sayılır.

## 10. Görüş (ajan ne görür?)

Ajanlar haritayı ya da kendi konumunu bilmez; dünyayı sadece ışınlarla görür.

- Baktığı yönün sağından soluna **180°**'lik bir açıya yayılmış **90 ışın**, her biri en fazla **25 m**.
- Her ışın üç şey söyler:
  - **Katı nesne** (ışını durdurur): duvar, takım arkadaşı ya da rakip, ve uzaklığı.
  - **Bayrak** (ışını durdurmaz): kendi bayrağı ya da rakip bayrağı, ve uzaklığı. Önünde katı bir nesne varsa görünmez.
  - **Üs** (ışını durdurmaz): kendi üssü ya da rakip üssü, ve uzaklığı. Önünde katı bir nesne varsa görünmez.
- Ajan kendi gövdesini görmez. İçinde durduğu daireyi (üs, bayrak) her ışında **0 uzaklıkta** görür.
- Taşınan bayrak taşıyıcının üstünde görünür. Sadece taşıyıcının kendisi göremez.
- Oyundan çıkmış (vurulmuş) ajanlar görünmez.

Ayrıca ajan şunları bilir: bir önceki aksiyonu, bayrak taşıyıp taşımadığı, kendi bayrağının ve rakip bayrağının direkte olup olmadığı, kendi üssünde olup olmadığı ve lazer bekleme süresi. Kalan süreyi ve hedeflerin yönünü **bilmez**.

## 11. Ödüller (eğitim için)

Her karar adımında her ajan bir ödül alır (`configs/environment.yaml` → `rewards`):

| Olay | Kim | Ödül |
| :--- | :--- | :--- |
| Sayı (capture) | Sayı yapan takımın **bütün** ajanları / rakip takımın bütün ajanları | **+10 / −10** (sıfır toplamlı) |
| Rakip bayrağını alma | Alan ajan | +1 |
| Kendi bayrağını geri getirme | Dokunan ajan | +1 |
| Rakibi vurma | Vuran ajan | +0.5 |
| Bayrak taşıyan rakibi vurma | Vuran ajan | +1 (vurma ödülüne ek) |
| Duvara değme | Değen ajan | −0.02 (her karar adımında) |
| Maç sonu | Kazanan takım / kaybeden takım / berabere | **+20 / −20 / 0** |

- Vurulmanın ayrı bir cezası yok. Kaybedilen zaman ve düşen bayrak zaten bedel.
- Lazer kapalıyken vurma ödülleri hep 0 kalır.

## 12. Maçın bitişi

| Nasıl bitti | Sinyal |
| :--- | :--- |
| Bir takım 3 sayıya ulaştı | `terminated = True` |
| 180 s doldu, kimse 3'e ulaşmadı | `truncated = True` |

İki durumda da ortam aynı adımda **kendiliğinden yeni maça başlar**. Biten maçın skoru ve olayları `info`'da kalır.
