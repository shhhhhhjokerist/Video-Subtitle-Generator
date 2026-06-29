#!/usr/bin/env bash
# ============================================================
# Video Subtitle Generator — Quick Start Script
# ============================================================
# Usage:
#   ./run.sh video.mp4                  # 基本使用
#   ./run.sh video.mp4 -s en -t zh      # 带参数
#   ./run.sh --install                  # 安装/检查依赖
#   ./run.sh --help                     # 显示帮助
# ============================================================

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# --- 配置 ---
CONDA_ENV="${CONDA_ENV:-}"                # 留空则使用当前环境
PYTHON="${PYTHON:-python}"                # Python 解释器

# --- 颜色 ---
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

print_help() {
    cat << EOF
${CYAN}Video Subtitle Generator${NC} — 视频字幕自动生成工具

${GREEN}快速开始:${NC}
  ./run.sh <video.mp4>               对视频自动识别语音并生成中文字幕
  ./run.sh <video.mp4> -s en -t zh   指定英语 → 中文
  ./run.sh <video.mp4> --extract-sub 提取内嵌字幕

${GREEN}命令:${NC}
  --install      安装/检查 Python 依赖包
  --check        检查环境和依赖
  --help         显示此帮助信息

${GREEN}常用示例:${NC}
  ./run.sh movie.mp4                             自动检测 → 中文
  ./run.sh movie.mp4 -s en -t zh                 英语 → 中文
  ./run.sh movie.mp4 -m medium                   高准确度模型
  ./run.sh movie.mp4 -s zh --no-translate        仅语音识别（不翻译）
  ./run.sh movie.mp4 --extract-sub               提取内嵌字幕
  ./run.sh movie.mp4 --probe-subs                查看字幕流
  ./run.sh movie.mp4 -o /path/to/output.srt      指定输出路径

${GREEN}模型:${NC}
  tiny    — 最快，最低资源占用 (~1GB)
  base    — 较快 (~1GB)
  small   — 推荐，均衡 (~2GB)
  medium  — 更好准确度 (~5GB)
  large-v3 — 最好准确度 (~10GB)

${GREEN}环境变量:${NC}
  CONDA_ENV   指定 conda 环境名（默认使用当前环境）
  PYTHON      Python 解释器路径（默认 python）
EOF
}

# --- 检查依赖 ---
check_deps() {
    local missing=0
    local packages=("imageio_ffmpeg" "faster_whisper" "srt" "deep_translator")

    echo -e "${CYAN}检查 Python 依赖...${NC}"
    for pkg in "${packages[@]}"; do
        if $PYTHON -c "import $pkg" 2>/dev/null; then
            echo -e "  ${GREEN}[ok]${NC}  $pkg"
        else
            echo -e "  ${RED}[miss]${NC} $pkg"
            missing=1
        fi
    done

    if [ $missing -eq 0 ]; then
        echo -e "${GREEN}所有依赖已安装。${NC}"
    else
        echo -e "${YELLOW}缺少依赖，运行 ./run.sh --install 安装。${NC}"
    fi

    # 检查 Python 版本
    local py_ver=$($PYTHON --version 2>&1)
    echo -e "  Python: ${GREEN}$py_ver${NC}"

    return $missing
}

# --- 安装依赖 ---
install_deps() {
    echo -e "${CYAN}安装依赖包...${NC}"
    echo -e "  (不会修改已有包的版本)"
    echo ""

    $PYTHON -m pip install imageio-ffmpeg faster-whisper srt deep-translator

    echo ""
    echo -e "${GREEN}安装完成！${NC}"
    echo ""
    check_deps
}

# --- 激活 conda 环境（如果指定） ---
activate_conda() {
    if [ -n "$CONDA_ENV" ]; then
        echo -e "${CYAN}激活 conda 环境: ${CONDA_ENV}${NC}"

        # 查找 conda.sh
        local conda_sh=""
        if [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
            conda_sh="$HOME/anaconda3/etc/profile.d/conda.sh"
        elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
            conda_sh="$HOME/miniconda3/etc/profile.d/conda.sh"
        elif [ -f "/opt/anaconda3/etc/profile.d/conda.sh" ]; then
            conda_sh="/opt/anaconda3/etc/profile.d/conda.sh"
        fi

        if [ -n "$conda_sh" ]; then
            source "$conda_sh"
            conda activate "$CONDA_ENV"
        else
            echo -e "${YELLOW}[warn] 找不到 conda.sh，跳过环境激活${NC}"
        fi
    fi
}

# --- 主逻辑 ---
main() {
    # 无参数 → 显示帮助
    if [ $# -eq 0 ]; then
        print_help
        exit 0
    fi

    # 特殊命令
    case "$1" in
        --help|-h)
            print_help
            exit 0
            ;;
        --install)
            activate_conda
            install_deps
            exit 0
            ;;
        --check)
            activate_conda
            check_deps
            exit $?
            ;;
    esac

    # 运行 main.py
    activate_conda

    # 先快速检查依赖
    if ! $PYTHON -c "import imageio_ffmpeg" 2>/dev/null; then
        echo -e "${YELLOW}依赖未安装，正在自动安装...${NC}"
        install_deps
        echo ""
    fi

    echo -e "${CYAN}启动字幕生成...${NC}"
    echo ""

    $PYTHON "$SCRIPT_DIR/main.py" "$@"

    local exit_code=$?
    if [ $exit_code -eq 0 ]; then
        echo ""
        echo -e "${GREEN}完成！${NC}"
    fi
    exit $exit_code
}

main "$@"
