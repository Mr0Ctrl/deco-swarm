# DECO-SWARM Komutları

> Kurulum, test, simülasyonu çalıştırma, eğitim ve ajanı test etme komutları. Ubuntu 22.04 + NVIDIA GPU için yazıldı. Bütün komutlar **repo kök dizininde** çalıştırılır.
> Oyunun kuralları: [`oyun_kurallari_tr.md`](oyun_kurallari_tr.md). Ortamın teknik arayüzü: [`SIM_CONTRACT.md`](SIM_CONTRACT.md).

| Bölüm | Durum |
| :--- | :--- |
| 1–5: Kurulum, testler, simülasyon, config, hız ölçümü | ✅ Çalışıyor |
| 6: Eğitim | ⏳ Henüz yok (Faz 2.4–2.6) |
| 7: Eğitilmiş ajanı test etme | ⏳ Henüz yok (Faz 2.8) |

---

## 1. Kurulum

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh        # uv yoksa (sonra terminali yeniden aç)
git switch integration                                 # ya da birleştirildiyse: git switch main
uv sync                                                # Python 3.12 + bütün bağımlılıklar (uv.lock'taki sürümler)
uv run python -c "import jax; print(jax.devices())"   # CudaDevice görünmeli
```

- `nvidia-smi` çalışmıyorsa önce sürücüyü kur: `sudo ubuntu-drivers install`.
- `uv sync` projeyi `src` paketi olarak kurar. Bu sayede `from src.envs import CTFEnv` her yerden çalışır.
- Yeni bağımlılık eklemek için: `uv add <paket>`. Bu komut `pyproject.toml` ve `uv.lock`'u günceller, ikisini de commit'le.

## 2. Testler

```bash
uv run pytest                          # bütün testler
uv run pytest -q                       # kısa çıktı
uv run pytest tests/test_laser.py -v   # tek dosya, test adlarıyla
uv run pytest -k capture               # adında "capture" geçen testler
uv run pytest -x                       # ilk hatada dur
```

- `test_jax_gpu` GPU yoksa başarısız olur. Bu bilerek böyle: CUDA kurulumu bozuksa bunu fark etmek için var.
- `tests/conftest.py` XLA'yı deterministik moda alır, böylece determinizm testleri bit bit aynı sonucu karşılaştırabilir.

## 3. Simülasyonu çalıştırma (viewer)

```bash
uv run python scripts/play.py                                   # klavyeyle oyna (ctf_pillars, 2v2)
uv run python scripts/play.py --map ctf_open                    # başka harita
uv run python scripts/play.py --mode random                     # bütün ajanlar rastgele oynar, sen izlersin
uv run python scripts/play.py --mode random --laser             # lazer açık
uv run python scripts/play.py --team-size 3 --agent 2           # 3v3, red_2'yi kontrol et
```

**Seçenekler**

| Seçenek | Varsayılan | Açıklama |
| :--- | :--- | :--- |
| `--mode human` / `random` | `human` | `human`: seçili ajanı sen kontrol edersin, diğerleri durur. `random`: hepsi rastgele oynar. |
| `--map <ad>` | `ctf_pillars` | `configs/maps/<ad>.yaml` |
| `--team-size 1..5` | config'teki değer (2) | Takım başına ajan sayısı |
| `--agent <i>` | `0` | Başlangıçta kontrol edilen/izlenen ajan (0 = `red_0`) |
| `--laser` | kapalı | Config kapalı olsa bile lazeri açar (config dosyasını değiştirmez) |
| `--seed <n>` | `0` | Rastgele spawn ve rastgele aksiyonlar için tohum |
| `--max-frames <n>` | `0` (sınırsız) | n kareden sonra kapanır |

**Kontroller**

| Tuş | İş |
| :--- | :--- |
| W / S | İleri / geri |
| A / D | Sola / sağa yan adım |
| Q / E ya da ← / → | Sola / sağa dön |
| Space | Ateş (sadece lazer açıkken) |
| Tab | Sonraki ajana geç |
| C | Kamera seçili ajanı takip etsin / etmesin |
| F1 | Seçili ajanın ışınlarını göster / gizle |
| F2 | Maçı sıfırla |
| Fare tekerleği | Yakınlaş / uzaklaş |
| Sağ tık + sürükle | Kamerayı kaydır |
| Esc | Çık |

- Viewer saniyede 60 kare çizer ve her karede bir fizik tick'i ilerletir. Aksiyonlar ajanlardaki gibi saniyede 10 kez okunur.
- Sayı olunca ve maç bitince terminale skor yazılır.
- Ekransız (pencere açmadan) kısa bir çalıştırma, örneğin bir sunucuda:
  ```bash
  SDL_VIDEODRIVER=dummy uv run python scripts/play.py --mode random --laser --max-frames 300
  ```

## 4. Config değiştirme

Bütün ayarlar `configs/` altında, birimler metre ve saniye:

| Dosya | İçerik |
| :--- | :--- |
| `agent.yaml` | Gövde (yarıçap, hız), algılama (ışın sayısı, açı, menzil), lazer (`enabled`, menzil, bekleme) |
| `environment.yaml` | Maç (`max_steps`, `action_repeat`, `team_size`, `score_limit`), kurallar, ödüller |
| `simulation.yaml` | Fizik (`tick_hz`, çarpışma tekrarı), sabit dizi boyutları |
| `render.yaml` | Pencere ve kamera (`pixels_per_meter`, zoom) |
| `maps/*.yaml` | Haritalar |

Sık yapılan değişiklikler:
- Lazeri kalıcı olarak açmak: `agent.yaml` → `tagger.enabled: true`
- Duvar cezasını kapatmak: `environment.yaml` → `rewards.collision_penalty: 0.0`
- Sadece süre sınırı (skor limiti yok): `environment.yaml` → `episode.score_limit: null`

Loader katıdır: bilinmeyen anahtar, eksik anahtar ya da yanlış tip varsa yol bilgisiyle hata verir, örneğin `agent.body: unknown keys ['radius_mm']`. Haritalar yüklenirken simetri ve geçerlilik kontrol edilir. Config ile ilgili bir hata alırsan önce mesajdaki yola bak.

## 5. Ortamı Python'dan kullanma ve hız ölçümü (SPS)

**Temel kullanım**

```python
import jax
from src.configs import compile_arena, load_all
from src.envs import CTFEnv

cfg = load_all("configs")
env = CTFEnv(cfg, compile_arena("configs/maps/ctf_pillars.yaml", cfg.simulation.physics))

obs, state = env.reset(jax.random.key(0))            # obs: (N, 909)
actions = jax.numpy.zeros((env.num_agents, 4), int)  # [ileri/geri, yan, dönüş, ateş]
obs, state, reward, terminated, truncated, info = env.step(jax.random.key(1), state, actions)

# binlerce env paralel: jax.jit(jax.vmap(env.step))
```

**Hız ölçümü:** Saniyedeki karar adımı (4096 env, 100 adım):

```bash
uv run python - <<'EOF'
import time, jax, jax.numpy as jnp
from src.configs import compile_arena, load_all
from src.envs import CTFEnv

B, T = 4096, 100                                     # paralel env sayısı, ölçülen adım sayısı
cfg = load_all("configs")
env = CTFEnv(cfg, compile_arena("configs/maps/ctf_pillars.yaml", cfg.simulation.physics))
step, dims = jax.vmap(env.step), jnp.array(env.action_dims)

@jax.jit
def run(key):
    _, state = jax.vmap(env.reset)(jax.random.split(key, B))
    def body(carry, k):
        state, acc = carry
        k1, k2 = jax.random.split(k)
        actions = jax.random.randint(k1, (B, env.num_agents, 4), 0, dims)
        obs, state, reward, *_ = step(jax.random.split(k2, B), state, actions)
        return (state, acc + obs.sum() + reward.sum()), None   # obs kullanılmazsa XLA raycast'i siler
    (_, acc), _ = jax.lax.scan(body, (state, 0.0), jax.random.split(key, T))
    return acc

run(jax.random.key(0)).block_until_ready()          # ilk çağrı: derleme
t0 = time.perf_counter(); run(jax.random.key(1)).block_until_ready(); dt = time.perf_counter() - t0
print(f"{jax.default_backend()}: {B} env x {T} adım -> {B * T / dt:,.0f} karar adımı/s")
EOF
```

- Ölçümde gözlemin kullanılması önemli. Kullanılmazsa XLA ışın hesabını ölü kod sayıp siler ve sonuç gerçekte olduğundan çok yüksek çıkar.
- Lazer açıkken ölçmek için önce `agent.yaml`'da `tagger.enabled: true` yap.
- Bir karar adımı 6 fizik tick'idir. Tick hızı için sonucu 6 ile çarp.

## 6. Eğitim ⏳ henüz yok

> Eğitim kodu (ağ, PPO, log, checkpoint) Faz 2.3–2.5'te yazılacak. Aşağıdaki komutlar [`new/faz2_tr.md`](new/faz2_tr.md)'deki **plan**, şu an **çalışmaz**. Kod yazıldıkça bu bölüm güncellenecek.

```bash
uv run python scripts/train.py --exp f2_1v0_mlp           # 1v0 görevi, MLP model
uv run python scripts/train.py --exp f2_1v0_gru           # 1v0 görevi, 1D-CNN + GRU model
uv run python scripts/train.py --resume runs/<run>        # son checkpoint'ten devam
uv run tensorboard --logdir runs/                         # eğitim eğrileri (tensorboard bağımlılığı henüz eklenmedi)
```

Plana göre:
- Deney ayarları `configs/experiments/<deney>.yaml`'da, temel config'in üstüne yazılıyor.
- Her eğitim `runs/<tarih>_<deney>/` klasörü açıyor: `config.yaml` (kullanılan config), `tb/` (TensorBoard), `ckpt/` (checkpoint'ler).
- Takip edilecek metrikler: `return`, `success_rate`, `ep_len`, kayıplar, `entropy`, `approx_kl`, `clip_frac`, `SPS`.
- Faz 2 kapısı: `ctf_pillars`'ta 1v0, GRU modeliyle **≥%90 başarı**.

Şu an yapılabilen tek eğitim parçası GAE: `src/training/gae.py`, testi `uv run pytest tests/test_gae.py`.

## 7. Eğitilmiş ajanı test etme ⏳ henüz yok

> Faz 2.8'de `scripts/play.py`'ye politika yükleme eklenecek. Aşağıdaki komutlar **plan**, şu an **çalışmaz**.

```bash
uv run python scripts/play.py --policy runs/<run>/ckpt --exp f2_1v0_gru            # politikayı izle (örneklemeli)
uv run python scripts/play.py --policy runs/<run>/ckpt --exp f2_1v0_gru --greedy   # her adımda en olası aksiyon
```

Plana göre:
- Bütün ajanlar politikayla oynar. `Tab` ile seçtiğin ajanı klavyeyle ele alabilirsin (insan + ajan karışık mod).
- HUD'da seçili ajanın değer tahmini `V(s)` ve aksiyon olasılıkları görünür.
- Başarı ölçümü (çok sayıda maçta başarı oranı) için ayrı bir değerlendirme komutu henüz planlanmadı. `src/eval/` bunun için ayrılmış boş bir paket.

Bu özellik gelene kadar politikasız test için: `--mode random` ile rastgele ajanları izle, ya da `--mode human` ile kendin oyna.
