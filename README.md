# Fire Simulation Digital Twin — 多物理模式閉環耦合火場爆炸數位孿生系統

> 國科會大專學生研究計畫：**《火場模擬數位孿生之多物理模式耦合流程建置與實例驗證》**  
> 實證案例：2023 年屏東明揚國際工廠火災爆炸事件（有機過氧化物 `C40-P / C16H32O4` 氣雲蓄積、爆炸破窗與通風劇變閉環推演）

本專案建立一套**跨平台（Windows / Linux / macOS）、自動化、可重現**的多物理場閉環耦合分析管線，串接開源火災動力模擬 **FDS 6.x**、開源爆炸流體模擬 **BlastFOAM v6.2.0（Docker）** 與有限元素結構動力分析 **Abaqus/Explicit**，完整實現「**火災升溫與燃料累積 → 自動爆炸觸發 → 三維爆壓傳播 → 高溫軟化與結構破窗 → 破口幾何回傳火場改變通風**」之動態閉環模擬。

---

## 系統閉環耦合架構

```mermaid
flowchart LR
    S1["Stage 1: FDS 6.x<br/>180 s 基準火場模擬<br/>(C40-P 燃燒與氣雲累積)"]
    TR["爆炸觸發判定與 TNT 換算<br/>trigger.py + tnt_converter.py<br/>(自動偵測 t = 70.03 s, W = 1.08 kg)"]
    S2["Stage 2: BlastFOAM v6.2.0<br/>Docker 平行 + 362 °C 高溫 + AMR<br/>(0–25 ms, 50 幀高解析壁面 VTK)"]
    S3["Stage 3: 雙場空間映射層<br/>cKDTree 次分米對位 (6.1–13.1 cm)<br/>(FDS 高溫場 + BlastFOAM 牆面超壓)"]
    ABQ["Stage 3→4: Abaqus/Explicit<br/>1F 東北角多材質子結構 (442 節點)<br/>(RC CDP + 6 mm 脆裂玻璃 + 鋼構)"]
    S4["Stage 4: FDS 動態閉環回饋<br/>timed_breach (t = 70.03 s)<br/>(自動開啟 4 處 / 8.1 m² 破窗 &HOLE)"]

    S1 -->|"3D PLOT3D / DEVC"| TR
    TR -->|"trigger.json / tnt_params.json"| S2
    S2 -->|"50 幀 wallOverpressure VTK"| S3
    S1 -.->|"t = 70.03 s 三維溫度場 (76–926 °C)"| S3
    S3 -->|"多材質耦合 .inp"| ABQ
    ABQ -->|"ODB → damaged STL / damage_summary.json"| S4
    S4 -->|"幾何更新閉環 (180 s 對照模擬)"| S1
```

---

## 明揚工廠實例驗證核心成果

| 耦合階段 | 核心實測成果（全流程真實求解器驗證） |
|---|---|
| **Stage 1（FDS 基準火場 ＋ 爆炸偵測）** | 自動於 **`t = 70.03 s`** 偵測 1F 東北角 C40-P 可燃氣雲達觸發條件（雲團 `29.0 m³`、燃料 `2.01 kg`、`T = 362.2 °C`），換算等效 **`W_TNT = 1.08 kg`**（`α = 0.1`）。 |
| **Stage 2（BlastFOAM 25 ms 高溫爆波）** | 真實 `362.2 °C` 火場高溫理想氣體（`c₀ = 505.3 m/s`）、50 幀 `0.5 ms` 壁面超壓快照：`R = 6 m` 實測 `23.26 kPa` 與 Kingery-Bulmash 理論僅差 **`+5.0%`**（高溫抵達時間誤差 **`+3.1%`**），並捕捉東牆 **`1.91×`** 反射放大效應（`13.06 kPa`）與完整正負壓雙相。 |
| **Stage 3（空間對位與雙場映射）** | FDS 溫度場（`76.2 ~ 925.8 °C`）與 BlastFOAM 峰值超壓（2F 樓板 `152.3 kPa`、玻璃窗 `75.5 kPa`、北牆 `75.2 kPa`、東牆 `36.0 kPa`）以 **`6.1–13.1 cm`** 次分米精度對位至多材質子結構，並補上 `25→27 ms` 平滑衰減尾段。 |
| **Stage 3→4（Abaqus/Explicit 2026）** | 442 節點 / 487 單元多材質模型（Eurocode 2/3 高溫折減 ＋ `*MPC PIN` 鋁窗鉸接），`0–40 ms` 0 Error / 0 Warning 完成求解（能量漂移僅 **`0.0006%`**）：6 mm 退火玻璃窗真實碎裂 **`9 / 34 單元（26.5%）`**（`max U = 61.2 mm`、`max Mises = 23.4 MPa`），RC 牆板與鋼構框架維持承載。 |
| **Stage 4（FDS 180 s 破窗閉環對比）** | `t = 70.05 s` 開啟 4 處破窗 `&HOLE`（`8.07 m²`）後，外界補氧引發劇烈二次增燃：峰值 HRR 由 `230.6 MW → 438.0 MW`（**`+89.9% / +207.4 MW`**）、70–180 s 總釋熱量 **`+26.9% (+4.9 GJ)`**、1F 火區同時點最大升溫 **`+636.1 °C`**，並誘發 `+102.9 Pa` 復燃壓力脈衝與 2F 側排降溫 `-70.3 °C`。 |

---

## 環境需求與一鍵安裝

本專案已針對 **Windows / Linux / macOS** 進行跨平台路徑與字型最佳化，並提供自動化環境檢查工具。

### 1. 軟體相依清單

| 軟體 / 工具 | 版本需求 | 安裝方式 | 必要性 |
|---|---|---|---|
| **Python** | `>= 3.11` | 建議搭配 [`uv`](https://docs.astral.sh/uv/)（或標準 `pip`） | 必要 |
| **Docker** | Docker Desktop / Engine | [docker.com](https://www.docker.com/)（透過本專案 [Dockerfile](Dockerfile) 一鍵建置 BlastFOAM） | 必要（Stage 2） |
| **NIST FDS & Smokeview** | `FDS 6.x`（已測 `6.11.1`） | [NIST FDS-SMV 官方免費下載](https://pages.nist.gov/fds-smv/downloads.html) | 必要（Stage 1 & 4） |
| **Abaqus/Explicit** | `2020–2026`（含免費 **Learning Edition 2026**） | [Dassault Systèmes Learning Edition](https://www.3ds.com/edu/education/students/solutions/abaqus-le)（免費版上限 1,000 節點 / 1 CPU，本子結構模型 442 節點完全相容） | **選配**（無安裝時可於 Stage 4 加 `--simulate-damage` 完整跑通） |
| **ParaView**（選配） | `5.11+` | [paraview.org](https://www.paraview.org/download/)（檢視 BlastFOAM 3D 衝擊波） | 選配（視覺化） |

### 2. 安裝 Python 套件（二擇一，一次裝齊全部相依套件）

```bash
git clone https://github.com/ch1ng9412/fire-simulation-digital-twin.git
cd fire-simulation-digital-twin/scripts
```

- **方式 A（推薦，使用 `uv` 完全鎖定版本）**：
  ```bash
  uv sync
  ```
- **方式 B（標準 `pip`＋虛擬環境）**：
  ```bash
  python -m venv .venv
  # Windows PowerShell: .\.venv\Scripts\Activate.ps1
  # Linux / macOS:      source .venv/bin/activate
  pip install -r requirements.txt
  pip install -e . --no-deps
  ```

### 3. 一鍵建置 BlastFOAM v6.2.0 Docker 映像檔

於**專案根目錄**執行（Dockerfile 會自動下載並編譯 OpenFOAM 9 ＋ BlastFOAM v6.2.0，不需手動設定 Linux 環境）：

```bash
docker build --target blastfoam -t blastfoam:v6.2.0 .
```

### 4. 一鍵環境檢核與單元測試

```bash
cd scripts

# 檢查 Python 套件、Docker BlastFOAM、FDS、Smokeview 與 Abaqus 就緒狀態
uv run python -m src.check_env

# 執行完整自動化測試套件（全新 clone 亦可直接通過）
uv run pytest test -v
```

> **跨平台環境變數覆寫（選配）**：若系統未將 FDS 或 Abaqus 加入 `PATH`，可設定以下環境變數：
> - `FDS_CMD`：指定 `fds` 或 `fds_local.bat` 路徑
> - `ABAQUS_CMD`：指定 `abaqus` 或 `abaqus.bat` 路徑
> - `ABAQUS_SCRATCH_DIR`：自訂純 ASCII 暫存目錄（本程式於 Windows 非 ASCII 使用者目錄下亦會自動隔離至純 ASCII 暫存路徑）
> - `BLASTFOAM_IMAGE`：覆寫預設 Docker 映像檔名稱（預設 `blastfoam:v6.2.0`）

---

## 端對端完整重現步驟（Reproducibility Guide）

以下指令於 Windows PowerShell 與 Linux / macOS Bash 皆相容（CLI 預設路徑已全面由 `PROJECT_ROOT` 動態解析，不依賴特定作業系統路徑分隔符）。

### Stage 1：FDS 180 秒基準火場模擬 ＋ 自動爆炸觸發判定

1. **執行 FDS 基準火場模擬**（4 MPI 核心，約 20–25 分鐘）：
   ```powershell
   # Windows PowerShell
   Set-Location fds/minyung_c40p_cloud
   & "C:\Program Files\firemodels\FDS6\bin\fds_local.bat" -p 4 -o 1 minyung_c40p_cloud.fds
   ```
   ```bash
   # Linux / macOS
   cd fds/minyung_c40p_cloud
   mpirun -np 4 fds minyung_c40p_cloud.fds
   ```

2. **執行爆炸觸發自動偵測**（產出 `data/trigger.json`）：
   ```bash
   cd ../../scripts
   uv run python -m src.fds.trigger --fds-case-dir ../fds/minyung_c40p_cloud --fds-chid minyung_c40p_cloud
   ```

---

### Stage 2：TNT 當量換算 ＋ BlastFOAM v6.2.0 爆炸超壓模擬

於 `scripts/` 執行主控管線（自動讀取 `data/trigger.json`、裁切 1F 東北局部流場、產生完整 BlastFOAM 案例並啟動 Docker 6 核心平行計算）：

```bash
uv run python main.py \
  --project-name minyung_blast \
  --fds-case minyung_c40p_cloud \
  --trigger-json ../data/trigger.json \
  --yield-factor 0.1 \
  --crop-half-xy 14 \
  --crop-half-z 6 \
  --cell-size 0.6 \
  --end-time 0.025 \
  --wall-write-interval 0.0005 \
  --max-cells 1500000 \
  --max-co 0.3 \
  --cores 6 \
  --run-docker
```

> **快速試跑與斷點續算提示**：若只想先驗證管線正確性，可將 `--end-time 0.010`（約 30–40 分鐘）或加上 `--dry-run-docker` 僅產出案例檔不啟動容器。預設已啟用局部裁切並將 `maxCo = 0.3`；若需凍結動態 AMR 進行穩定化續算，可附加 `--freeze-amr --no-clean`。

---

### Stage 3：FDS 高溫場 ＋ BlastFOAM 牆面超壓空間映射

將 50 幀壁面超壓 VTK 與 `t = 70.03 s` FDS 三維溫度場映射至明揚 1F 東北角多材質子結構（442 節點 / 487 單元，輸出至 `data/abaqus_coupling/`）：

```bash
uv run python -m src.coupling.map_loads_to_abaqus \
  --elem-size 1.0 \
  --zone-grid 4.0 \
  --step-duration 0.04
```

---

### Stage 3→4：Abaqus/Explicit 結構動力求解與破損匯出

- **情境 A：本機已安裝 Abaqus（支援免費 Learning Edition 2026，`--cpus 1`）**：
  ```bash
  uv run python -m src.abaqus.run_abaqus \
    --job-inp ../data/abaqus_coupling/abaqus_coupled_job.inp \
    --cpus 1 \
    --step BLAST_IMPACT
  ```
  求解完成（約 1–2 秒）後將自動產出：
  - `data/abaqus_coupling/abaqus_coupled_job.odb`（可用 Abaqus/Viewer 檢視 3D 應力、變形與破窗缺口）
  - `data/abaqus_coupling/damaged_structure.stl`
  - `data/abaqus_coupling/damage_summary.json`（記錄碎裂刪除單元與外接盒）
  - `data/abaqus_coupling/odb_component_metrics.json`（各構件 0–40 ms 時序指標，供 Stage C 繪圖）

- **情境 B：本機未安裝 Abaqus（純開源降級重現）**：  
  跳過本步驟，直接於下方 Stage 4 加上 `--simulate-damage`，系統會依據 Stage 3 真實映射之溫壓場自動評估破損單元並產出 `damage_summary.json`。

---

### Stage 4：FDS 180 秒結構破窗閉環回饋模擬

1. **產生動態破窗 FDS 案例**（於 `t = 70.03 s` 動態開啟所有破損 `&HOLE`，輸出至 `fds/minyung_post_blast/`）：
   ```bash
   # 有 Abaqus 實算結果時（預設讀取 data/abaqus_coupling/damage_summary.json）：
   uv run python -m src.coupling.stl_to_fds_restart --mode timed_breach --t-end 180.0

   # 若未安裝 Abaqus，改加 --simulate-damage：
   # uv run python -m src.coupling.stl_to_fds_restart --mode timed_breach --t-end 180.0 --simulate-damage
   ```

2. **執行 FDS 閉環對照模擬**（約 25–30 分鐘）：
   ```powershell
   # Windows PowerShell
   Set-Location ../fds/minyung_post_blast
   & "C:\Program Files\firemodels\FDS6\bin\fds_local.bat" -p 4 -o 1 minyung_c40p_cloud_post_blast.fds
   ```
   ```bash
   # Linux / macOS
   cd ../fds/minyung_post_blast
   mpirun -np 4 fds minyung_c40p_cloud_post_blast.fds
   ```

---

### Stage C：一鍵產出全套驗證圖表與量化表格（300 DPI）

完成 Stage 1–4 後，執行以下指令即可於 `data/report_figures/` 自動產出 **8 張 300 DPI 出版級圖表（`fig01`–`fig08`）** 與 **3 張核心驗證表格（`table01`–`table03` ＋ `report_tables_summary.md`）**：

```bash
cd ../../scripts
uv run python -m src.visualization.generate_report_figures
```

---

## 專案目錄結構

```text
fire-simulation-digital-twin/
├── Dockerfile                          # OpenFOAM 9 + BlastFOAM v6.2.0 容器建置檔
├── README.md                           # 本專案說明與完整重現指南
├── .gitignore                          # 自動排除大型 CFD/FEA 輸出、暫存與私密檔案
├── fds/
│   ├── 0928minyung.fds                 # 明揚廠房基礎幾何 FDS 檔
│   ├── minyung_360s/                   # 360 s 測試設定檔
│   ├── minyung_c40p_cloud/             # Stage 1：180 s C40-P 基準火場輸入檔
│   └── minyung_post_blast/             # Stage 4：含 4 處動態破窗 (&HOLE, 8.1 m²) 閉環 FDS 檔
└── scripts/
    ├── pyproject.toml                  # Python 套件與專案設定（uv / hatchling）
    ├── uv.lock                         # uv 精準鎖定版本檔
    ├── requirements.txt                # 標準 pip 跨平台鎖定相依清單
    ├── main.py                         # Stage 2 主控管線 CLI
    ├── src/
    │   ├── check_env.py                # 跨平台環境就緒一鍵檢核工具
    │   ├── config/setting.py           # 專案路徑與全域參數
    │   ├── fds/                        # FDS 解析、輸出驗證與 3D 爆炸觸發偵測
    │   ├── blastfoam/                  # TNT 換算、流場裁切、Jinja2 模板與 Docker 封裝
    │   ├── coupling/                   # 雙場空間映射、子結構建模與 FDS 閉環幾何回饋
    │   ├── abaqus/                     # Abaqus CLI 執行器、ODB 破損 STL 與指標擷取
    │   └── visualization/              # Stage C 300 DPI 圖表與 Kingery-Bulmash 驗證產生器
    └── test/                           # pytest 自動化單元與整合測試（21 項測試）
```

> **說明**：`data/`、`blastfoam/minyung_blast/` 與各軟體運算產出（`.q`、`.restart`、`.vtk`、`.odb` 等數 GB 檔案）均已設定於 `.gitignore`，Clone 後依上方步驟即可完整重建。

---

## 主要參考標準與開源工具

- **NIST FDS & Smokeview**：McGrattan et al., *Fire Dynamics Simulator Technical Reference Guide*
- **BlastFOAM v6.2.0**：Synthetik Applied Technologies, OpenFOAM-based compressible multi-phase blast solver
- **Kingery-Bulmash (1984) / UFC 3-340-02**：*Airblast Parameters from TNT Spherical Air Burst and Hemispherical Surface Burst*
- **Eurocode 2 (EN 1992-1-2)** & **Eurocode 3 (EN 1993-1-2)**：高溫混凝土與結構鋼材料強度與勁度折減本構
- **ASTM E1300**：建築平板退火玻璃抗爆強度參數參考
