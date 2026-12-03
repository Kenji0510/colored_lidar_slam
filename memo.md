# NAS
sudo mount -t nfs 10.10.10.10:/mnt/NAS/nfs /mnt/nas

# Mid70（既定値）
cargo run --release -- --lidar mid70

# Airy96
cargo run --release -- --lidar airy96

# ヘルプ
cargo run -- --help


# 12022026
cargo run --release -- --lidar avia --image-time-offset=-0.0174