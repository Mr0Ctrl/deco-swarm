# Entegrasyon Kararları: `main` + `mozkaya_new`

> **Amaç:** İki branch'i ortak bir `integration` branch'inde birleştirmeden önce temel kararları birlikte vermek.
> **Nasıl doldurulur:** Her sorunun altında iki tarafın mevcut durumu yazıyor. **Karar** satırını doldur, gerekirse **Not** ekle. Anlaşamadığımız maddeleri işaretle, onları konuşarak çözelim.

---

## Arka plan

İki branch de aynı başlangıç commit'inden (`abcec45`) çıktı ve paralel ilerledi. `main`'deki config dosyaları (`agent`, `environment`, `simulation`, `render`, `maps/`) `mozkaya_new`'de **ortak temel** olarak alındı. Bu dosyalar metreye çevrildi (20 px = 1 m) ve FTW kurallarına göre güncellendi. Kod ise ayrı yazıldı.

### `mozkaya_new`'de neler var (kısa tur)

```
src/deco_swarm/
├── config/     schema.py (iç içe frozen dataclass'lar), loader.py (katı YAML yükleyici),
│               arena.py (harita → sabit shape'li Arena PyTree + simetri kontrolü)
├── sim/        kinematics.py, collision.py, raycast.py, state.py (EnvState), rules.py (FTW kuralları)
├── envs/       ctf_env.py (CTFEnv: reset/step/obs/ödül/auto-reset)
├── rendering/  viewer.py (pygame)
└── training/   gae.py (GAE, lax.scan reverse)
scripts/play.py           klavyeyle oynama
scratch/sps.py            hız ölçümü
documents/SIM_CONTRACT.md sim'in dış arayüzü (birimler, aksiyon, gözlem, step çıktısı), şu an v1
documents/new/            roadmap + faz planları (faz0, faz1, faz2)
tests/                    70 test
```

**Env arayüzü (eğitim kodunun göreceği tek yüzey):**
```python
env = CTFEnv(configs, arena)
obs, state = env.reset(key)                     # obs: (N, 1010) float32
obs, state, reward, terminated, truncated, info = env.step(key, state, actions)  # actions: (N, 4) int
```
- `reset` spawn noktalarını key ile **rastgele** seçiyor.
- `step` 4 fizik tick'i çalıştırıyor: kinematik → çarpışma → kurallar.
- Ödül: capture sıfır toplamlı (skor yapan takım +, rakip −). Bayrak alma ve geri getirme bireysel. Maç sonunda kazanan +, kaybeden −.
- Bölüm bitince aynı `step` içinde kendiliğinden yeni maç başlıyor (**auto-reset**). Biten maçın skoru `info`'da kalıyor.
- Her şey saf fonksiyon, yani `jit(vmap(env.step))` ile binlerce env paralel koşuyor.

### Karşılaştırma

| | `main` | `mozkaya_new` |
| :--- | :--- | :--- |
| Sim | kinematik, çarpışma, 2 katmanlı raycast, FTW kuralları, **lazer + respawn + bayrak düşürme** | kinematik, çarpışma, 3 gruplu raycast, FTW kuralları. **Lazer yok** (state alanları ve yerdeki bayrak mantığı hazır) |
| Env arayüzü | `step_world`: state + gözlem + olaylar. Ödül fonksiyonu yok, spawn'lar sabit | `CTFEnv` (yukarıda) |
| Viewer | 60 FPS, kamera kaydırma/zoom/takip, lazer ışını çizimi | 15 Hz, sabit kamera, seçili ajanın ışınları, HUD |
| Config | YAML, kod içi varsayılanlar | YAML (metre), katı doğrulama, harita simetri kontrolü |
| Testler | 21 | 70 (determinizm ve gözlem simetrisi dahil) |
| SPS (RTX 4060, ctf_pillars, 4096 env, aynı ölçüm yöntemi) | yaklaşık 0.37M karar adımı/s (6 tick, lazer dahil) | yaklaşık 0.63M karar adımı/s (4 tick, lazer yok) |
| Belgeler | `documents/01–06` güncellendi | `documents/SIM_CONTRACT.md`, `documents/new/`. Eski `01–06` `documents/previous/` altına taşındı |

**Merge simülasyonu:** Git seviyesinde çakışma çok az. Sadece `configs/*.yaml` (4 dosya) ve `tests/test_raycast.py` çakışıyor. Ancak iki taraf farklı klasör yapıları kullandığı için düz bir merge, aynı repoda **iki paralel sim** bırakır. Bu yüzden önce aşağıdaki kararları vermemiz gerekiyor.

---

## A. Temel kararlar

**A1. Entegrasyonun temeli hangi kod tabanı olacak?** (`main` / `mozkaya_new` / modül modül karışık)
- `main`'in güçlü yanları: lazer, respawn ve bayrak düşürme hazır. Viewer daha gelişmiş.
- `mozkaya_new`'in güçlü yanları: eğitime hazır env arayüzü (ödül, auto-reset, rastgele spawn), katı config, daha fazla test. Ölçümde tick başına yaklaşık 1.7 kat hızlı. Başlıca sebep çarpışmanın segmentler üzerinde sıralı değil, tek seferde vektörel hesaplanması.
- Karar: İkisini modül modül birleştireceksin. İkisinin de iyi kötü yanlarını aşağıdaki soruların cevaplarına göre incele ve birleştirip bir branch oluştur.
- Not: Uygulandı (`integration` branch'i). Temel: `mozkaya_new`'in env/config/kural/çarpışma kodu. `main`'den: lazer + respawn + bayrak düşürme (`src/sim/laser.py`), `collided`, 5 katmanlı viewer + kamera, `play.py` özellikleri, gözlem düzeni.

**A2. Temel olmayan taraftan hangi parçalar taşınacak?** (örn. lazer, respawn, bayrak düşürme, viewer kamerası, `collided` bayrağı, env arayüzü, katı config…)
- Karar: Burasını da sen yine soru cevaplarından al.
- Not:

**A3. Entegrasyon bitene kadar sim'e yeni özellik eklemeyi durduruyor muyuz?** (evet / hayır, süre)
- Karar: Evet.
- Not:

---

## B. Oyun ve sim sözleşmesi

**B1. Birim ve eksen**
- `main`: piksel, `+y` aşağı (ekran düzeni). Kamera dünya birimini doğrudan piksel olarak kullanıyor.
- `mozkaya_new`: metre/saniye/derece, `+y` yukarı, açılar `+x`'ten saat yönünün tersine. Piksel sadece viewer'da var (`render.camera.pixels_per_meter: 20`). Viewer `y`'yi çizerken ters çeviriyor. Config anahtarlarında birim yazıyor (`radius_m`, `linear_speed_mps`, `cooldown_s`). Ortak config'ler bu şekilde zaten metreye çevrildi.
- Karar: mozkaya_new sistemi, sol alt 0,0. 
- Not:

**B2. Aksiyon uzayı**
- `main`: `[hareket(5: yok/ileri/geri/sol/sağ), dönüş(3), ateş(2)]` = 30 kombinasyon. Tek bir hareket yönü seçiliyor, ileri + yan aynı anda yapılamıyor.
- `mozkaya_new`: `[ileri/geri(3), yan adım(3), dönüş(3), ateş(2)]` = 54 kombinasyon. FTW'deki gibi ileri ve yan bağımsız. Çapraz harekette hız normalize ediliyor.
- Karar: mozkaya_new gibi 54 kombinasyon.
- Not:

**B3. Karar hızı ve maç süresi**
- `main`: `action_repeat: 6` → 10 Hz, `max_steps: 1800` → 3 dk.
- `mozkaya_new`: `action_repeat: 4` → 15 Hz, `max_steps: 4500` → 5 dk. FTW'de de aynı: 15 karar/s, 4 tick tekrarı, 5 dk = 4500 adım. Erken eğitim deneylerinde config ile kısaltılması planlanıyor.
- Karar: actiona_repeat: 6, max_steps: 4500 olsun.
- Not: B4'teki "süre 180 sn" ile çelişiyordu (6 tick'te 4500 adım = 450 s). 180 s seçildi: `action_repeat: 6`, `max_steps: 1800`.

**B4. Maç nasıl bitiyor?**
- `main`: `score_limit: 3`'e ulaşan takım kazanıyor ya da süre doluyor.
- `mozkaya_new`: `score_limit: null`, yani sadece süre (FTW'de skor limiti yok, beraberlik mümkün). Kod `score_limit` bir sayı olursa onu da destekliyor.
- Karar: Her ikisi de olsun. score_limit: 3, süre de 180 sn olsun.
- Not: Uygulandı: `score_limit: 3`, `max_steps: 1800` (10 Hz × 180 s).

**B5. Süre dolması `terminated` mı `truncated` mı sayılıyor?**
- `main`: skor limiti → `terminated`, süre → `truncated`.
- `mozkaya_new`: süre → `terminated`, `truncated` hep `False`. Sebebi: kalan süre gözlemde var ve maç 5 dakikada gerçekten bitiyor. Bu yüzden GAE'de değeri sıfırlamak doğru (`documents/SIM_CONTRACT.md`).
- Karar: main'deki gibi olsun.
- Not: Süre gözlemde olmadığı için bu doğru seçim. Eğitimde bootstrap notu için `SIM_CONTRACT` → "Note for training".

**B6. Raycast düzeni**
- `main`: 2 katman, ışın başına 12 değer. Katman 1 katı nesneler (duvar/ajan). Katman 2 bayrak ve üs; önlerinde katı bir şey yoksa görülüyorlar. Ayrıca her ışının sabit açısı (`rel_cos`, `rel_sin`) var.
- `mozkaya_new` (`SIM_CONTRACT` v1): aynı fikir, 3 grup, ışın başına 11 değer: katı `[d, duvar, takım arkadaşı, rakip, taşıyıcı biti]` + bayrak `[d, kendi, rakip]` + üs `[d, kendi, rakip]`. Sabit açı bilgisi yok, çünkü ışın sırası açıyı zaten belirliyor. Bu düzen `main`'deki fikirden alındı. İlk sürümde üsler ışını durduruyordu ve üssün içindeki ajan dışarıdan görünmüyordu. Bu kör nokta bu düzenle kapandı.
- Karar: Açılara gerek yok. mozkaya_new gibi olsun. Taşıyıcı biti de sanırım gereksiz ona da gerek yok farklı yerlerden çıkarılabiliyor gibi.
- Not: Uygulandı: ışın başına 10 değer (katı 4 + bayrak 3 + üs 3). Gözlem 909, `SIM_CONTRACT` v2.

**B7. Ajan bir dairenin (üs, bayrak) içindeyken o daireyi görüyor mu?**
- `main`: görüyor, mesafe 0 olarak.
- `mozkaya_new`: görmüyor. Bir daire sadece ışın dışarıdan girince görülüyor (bu kuralla ajan kendini de görmüyor). Kendi üssündeki ajan üssü görmüyor, ama içindeki bayrağı görüyor.
- Karar: main'deki gibi olsun.
- Not:

**B8. Taşınan bayrak ışınlarda görünüyor mu?**
- `main`: taşıyıcının üstünde görünüyor. Sadece bayrağı taşıyan ajanın kendisi göremiyor.
- `mozkaya_new`: bayrak görünmüyor. Işının çarptığı ajan bayrak taşıyorsa katı gruptaki "taşıyıcı" biti 1 oluyor.
- Karar: main'deki gibi olsun taşıyıcı bitini kaldırdık.
- Not:

**B9. Gözlemde hedeflere yön ve mesafe olacak mı?**
- `main`: yok. Hedefler sadece ışınlarla bulunuyor.
- `mozkaya_new`: var. Kendi üssüne ve rakip bayrağa (taşınıyor veya yerde olsa bile güncel konumu) `[cos, sin, mesafe/harita köşegeni]`, ajanın yönüne göre. Toplam 6 değer. FTW'de yoktu (sadece piksel). Öğrenmeyi hızlandırması bekleniyor. Faz 6'da etkisi bir ablation deneyiyle ölçülebilir.
- Karar: main'deki gibi olsun.
- Not:

**B10. Gözlemdeki öz-durum alanları**
- `main` (9 değer): önceki aksiyon (4), bayrak taşıyor mu, kendi bayrağı üste mi, rakip bayrağı üste mi, kendi üssünde mi, cooldown.
- `mozkaya_new` (14 değer):
  - bayrak taşıyor mu
  - kendi bayrağının durumu, one-hot (üste / taşınıyor / yerde)
  - rakip bayrağın durumu, aynı şekilde
  - respawn bekliyor mu
  - cooldown
  - kalan süre
  - önceki aksiyon (4: `fwd, left, turn ∈ {−1, 0, 1}`, `fire ∈ {0, 1}`, `main`'den alındı)
- Toplam gözlem `mozkaya_new`'de: 90 × 11 + 6 + 10 + 4 = **1010**.
- Karar: main'deki gibi olsun şimdilik sonra olmadı değiştiririz.
- Not:

---

## C. Lazer ve respawn

**C1. Kaç isabette vurulma?**
- `main`: tek isabet.
- `mozkaya_new`: lazer yok. Config'te `hits_to_tag: 1` var. FTW'de shield vardı (birden fazla isabet) ama sayı makalede verilmemiş.
- Karar: Tek isabette. Şimdilik kalkan vesaire yok.
- Not:

**C2. Lazer menzili ve cooldown süresi**
- İki tarafta da config'ten okunuyor. Şu anki değerler 250 px = **12.5 m** ve **0.8 s**. İkisi de FTW'de verilmemiş, bizim seçimimiz.
- Karar: Şuanki değerler ile devam et.
- Not:

**C3. Bayrak taşıyıcı ateş edebilir mi? Saha kısıtı var mı?**
- `main`: taşıyıcı ateş edebiliyor, saha kısıtı yok.
- `mozkaya_new`: config'te `carrier_can_fire: true`, saha kısıtı yok. FTW'de de böyle ("I tagged opponent with the flag" diye bir ödül olayı var).
- Karar: Evet ateş edebiliyor, saha kısıtı da yok.
- Not:

**C4. Respawn yeri ve süresi**
- `main`: takımın sabit spawn noktası, 2.5 s.
- `mozkaya_new`: henüz yok. Config'te `respawn_s: 2.5`. Spawn'lar `reset`'te maskeli spawn listesinden rastgele seçiliyor. Respawn'da da aynı yöntem kullanılabilir.
- Karar: main'deki gibi olsun.
- Not:

**C5. Respawn sonrası koruma süresi olacak mı?** (FTW'de bilgi yok.)
- İki tarafta da yok.
- Karar: Yok.
- Not:

**C6. Lazer ilk eğitim aşamasında (rakipsiz görevler) kapalı mı kalsın?** (`laser.enabled: false`)
- `mozkaya_new`'in Faz 2 planında ilk görev **1v0**: rakip yok, bayrağı al ve üsse getir. Lazer gerekmiyor.
- Karar: Evet kapalı kalsın.
- Not: `agent.tagger.enabled: false`. Viewer'da denemek için `scripts/play.py --laser`.

---

## D. Repo ve araçlar

**D1. Paket düzeni**
- `main`: `src/{configs,sim,rendering}`, kökte `src/__init__.py`, import'lar `from src.sim import ...`.
- `mozkaya_new`: `src/deco_swarm/{config,sim,envs,rendering,training,models,eval}`, import'lar `from deco_swarm.sim import ...`. `uv` ile editable kurulu bir paket, böylece testler ve script'ler her yerden import edebiliyor. `sim` ve `configs` gibi genel isimler başka paketlerle çakışabildiği için proje adının altına alındı.
- Karar: main'deki gibi olsun.
- Not: `src/{configs,sim,envs,rendering,training,models,eval}`, import'lar `from src.sim import ...`. `uv` ile birlikte çalışması için `pyproject.toml`'da `[tool.uv.build-backend] module-name = "src"`.

**D2. Bağımlılık yönetimi**
- `main`: `requirements.txt`.
- `mozkaya_new`: `uv` + `pyproject.toml` + `uv.lock`. Python 3.12, `jax[cuda12]`, `flax`, `optax`, `numpy`, `pyyaml`, `pygame`. Geliştirme bağımlılığı olarak `pytest`. Sürümler `uv.lock`'ta sabit, iki laptop da `uv sync` ile aynı ortamı kuruyor.
- Karar: mozkaya_new gibi olsun. 
- Not:

**D3. Harita klasörünün adı**
- `main`: `configs/maps/`.
- `mozkaya_new`: `configs/arenas/` (aynı iki harita, metre cinsinden).
- Karar: maps/ olsun.
- Not:

**D4. Config doğrulama**
- `main`: Bilinmeyen anahtarlar yok sayılıyor. Eksik alan veya eksik dosya olursa kod içindeki varsayılan değer kullanılıyor.
- `mozkaya_new`: katı.
  - Bilinmeyen anahtar, eksik anahtar, yanlış tip veya zorunlu alanda `null` → hata. Mesajda tam yol yazıyor, örneğin `agent.body: unknown keys ['radius_mm']`.
  - Kodda varsayılan değer yok. Bunun sebebi birim geçişi: YAML'da `radius` → `radius_m` yapılıp kod güncellenmezse esnek loader sessizce eski piksel değerini (10.0) kullanır.
  - Haritalar yüklenirken 180° dönme simetrisi ve geçerlilik (sınırlar, spawn sayısı) kontrol ediliyor.
- Karar: mozkaya_new gibi olsun.
- Not:

**D5. Viewer**
- `main`: 60 FPS çizim, kamera kaydırma/zoom/takip, lazer ışını çizimi, 5 katmanlı renderer.
- `mozkaya_new`: karar hızında (15 Hz) çizim, sabit kamera + zoom. Seçili ajanın ışınları çiziliyor: katı çarpışmalar çizgi, bayrak ve üs noktalar halinde. Ekranda görülen, ajanın gördüğüyle birebir aynı. HUD'da skor, süre ve seçili ajan var. Klavyeyle oynanabiliyor, `Tab` ile ajan değiştiriliyor, diğer ajanlar durabiliyor ya da rastgele hareket edebiliyor.
- Karar: main gibi olsun.
- Not:

**D6. `play.py` nerede duracak?**
- `main`: kök dizin.
- `mozkaya_new`: `scripts/play.py` (`uv run python scripts/play.py --map ctf_pillars --others random`).
- Karar: scripts/play.py olsun.
- Not:

**D7. `documents/01–06`'daki güncellemeler** (`main`: "finalized DeepMind obs and ruleset") ile `SIM_CONTRACT.md` ve `documents/new/` arasında çelişki var mı? Hangisi geçerli belge olacak?
- `mozkaya_new`'de geçerli belgeler:
  - `documents/SIM_CONTRACT.md`: arayüz
  - `documents/new/roadmap_tr.md`: fazlar
  - `documents/new/faz0_tr.md`, `faz1_tr.md`, `faz2_tr.md`: ayrıntılı planlar
- Eski `01–06` belgeleri `documents/previous/` altına taşındı.
- Karar: Çelişki yok. Sen bu belgeyi referans al.
- Not:

---

## E. Ortak çalışma düzeni

**E1. Branch akışı:** herkes `main`'den feature branch açıp PR ile birleştirir / başka
- Karar: Evet aynen böyle.
- Not:

**E2. PR review:** her PR'ı diğer kişi mi onaylıyor?
- Karar: Evet.
- Not:

**E3. `SIM_CONTRACT.md` değişiklikleri** iki kişinin onayını gerektiriyor mu? (Gözlem veya aksiyon değişirse eski checkpoint'ler çalışmaz. Bu yüzden belgede sürüm numarası tutuluyor.)
- Karar: Evet.
- Not:

**E4. CI:** GitHub Actions'ta CPU üzerinde `pytest` çalışsın mı? (GPU testi GPU yoksa atlanır.)
- Karar: Gerek yok.
- Not:

**E5. Entegrasyonu kim yapıyor? Merge commit'ini kim atıyor, PR'ı kim review ediyor?**
- Karar: Şuan ben yapıyorum. Merge commit ini kim denk gelirse. PR'ı karşılıklı edeceğiz.
- Not:

**E6. Entegrasyondan sonra iş bölümü** (örn. eğitim altyapısı / lazer + viewer / harita ve botlar)
- `mozkaya_new`'deki Faz 2 planı (`documents/new/faz2_tr.md`):
  - 2.1 deney config'leri
  - 2.2 env eklemeleri
  - 2.3 ağ
  - 2.4 PPO
  - 2.5 log + checkpoint
  - 2.6 1v0 eğitimi
  - 2.7 GRU
  - 2.8 AI izleme modu
- Karar: Bunu biz hallederiz önemli değil bu.
- Not:

---

## Sonraki adımlar (kararlar verildikten sonra)

1. Her iki branch'teki son değişiklikler commit + push edilir.
2. Temel branch'ten `integration` branch'i açılır. Diğer branch `--no-ff` ile merge edilir. Böylece iki tarafın da commit geçmişi korunur.
3. Çakışmalar ve paralel modüller bu dokümandaki kararlara göre çözülür.
4. Taşınacak parçalar ayrı commit'ler halinde, testleriyle eklenir.
5. Bütün testler, SPS ölçümü ve viewer kontrolü yapılır.
6. `integration` → `main` PR'ı açılır ve review edilir.
