# Folder model

Adapter LoRA hasil fine-tuning Qwen2.5-3B-Instruct disimpan di sini:

```text
models/qwen25-3b-uinsa-lora/
├── adapter_config.json
├── adapter_model.safetensors
└── tokenizer.json ...
```

Folder ini **tidak** ikut dalam paket Colab (bobot terlalu besar) dan
diabaikan oleh `.gitignore`.

Cara memperolehnya:

1. Jalankan `notebooks/02_finetune_qwen25_3b_qlora.ipynb` di Google Colab
   (runtime GPU T4).
2. Notebook menyimpan adapter ke
   `MyDrive/UINSAGPT_v3/models/qwen25-3b-uinsa-lora`.
3. Unduh folder itu ke `models/qwen25-3b-uinsa-lora` di mesin lokal.

Aplikasi (`app/app.py`) dan skrip evaluasi mendeteksi adapter ini otomatis:
kalau foldernya ada, `adapter_config.json` dipakai; kalau tidak, sistem tetap
jalan memakai model dasar `Qwen/Qwen2.5-3B-Instruct` tanpa LoRA.
