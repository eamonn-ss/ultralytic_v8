# yolo

## 环境配置
1. 命令如下：
    ```
    # Clone the ultralytics repository
    git clone https://github.com/ultralytics/ultralytics

    # Navigate to the cloned directory
    cd ultralytics

    # Install the package in editable mode for development
    pip install -e .
    ```
2. 上述环境配置，torch等并未安装gpu版本，需替换为gpu版本，
    ```
    # yolo 12,11,8
    torch                                2.6.0+cu118
    torchvision                          0.21.0+cu118
    ```

3. 查找系统级是否有ultralytics

    `sudo find / -type d -name "ultralytics" 2>/dev/null`

## 数据集路径问题

1. 在使用 YOLO 进行训练时，如果出现找不到训练集和测试集文件的问题，通常是由于路径配置错误导致的。

    YOLO 在查找路径时，会将以下三部分拼接起来：
     - `settings` 中的 `datasets_dir`
     - 数据集配置的 YAML 文件中的 `path`
     - 数据集配置的 YAML 文件中的 `train` 和 `val`

2. 通过以下方式来修改 datasets_dir：
    ```bash
    # 方式一
    from ultralytics import settings

    # View all settings
    print(settings)

    # Return a specific setting
    value = settings["runs_dir"]

    from ultralytics import settings

    # Update a setting
    settings.update({"runs_dir": "/path/to/runs"})

    # Update multiple settings
    settings.update({"runs_dir": "/path/to/runs", "tensorboard": False})

    # Reset settings to default values
    settings.reset()

    # 方式二（推荐）
    sudo vim ~/.config/Ultralytics/settings.json 
    ```

    将配置备份：`mv /home/botler/.config/Ultralytics/settings.json /home/botler/.config/Ultralytics/settings.json.bak.$(date +%Y%m%d_%H%M%S)`

    生成/查看当前版本的配置文件：`yolo settings`,重置为当前版本的默认配置（配置损坏时用）：`yolo settings reset`

    yolo settings 会自动生成 / 更新适配当前 ultralytics 版本的配置文件，而非手动创建。具体行为分两种情况：

    情况 1：首次执行（无配置文件）
    命令会在 用户主目录 的 .config/ultralytics 路径下，生成当前版本默认的配置文件（settings.yaml）；
    配置文件包含当前版本支持的所有参数（如模型下载路径、缓存路径、日志级别、默认设备等），完全匹配你安装的 ultralytics 版本。

    情况 2：已存在配置文件（版本升级 / 重新执行）
    命令会检查现有 settings.yaml 与当前版本的兼容性；
    自动补充新版本新增的配置项（保留原有配置值），移除旧版本废弃的配置项；
    最终生成的文件仍完全适配当前运行的 ultralytics 版本。

    settings.json 是用户级共享的。要彻底隔离，可以让每个环境使用不同的配置目录。

    XDG_CONFIG_HOME 的全称是 X Desktop Group Configuration Home,这个环境变量来自 XDG Base Directory Specification（X 桌面组基础目录规范），该规范由 Free Desktop.org 制定，目的是统一 Linux/Unix 系统中应用程序的配置文件、数据文件、缓存文件的存储路径，避免配置文件混乱地散落在用户主目录下。

    如果没有手动设置 XDG_CONFIG_HOME，系统会使用默认值：`$HOME/.config`,其中 $HOME 是当前用户的主目录（比如 /home/your_username）

    通过以下命令查看系统中 XDG_CONFIG_HOME 的当前设置`echo $XDG_CONFIG_HOME`,如果输出为空，说明使用的是默认值 ~/.config

    除了 XDG_CONFIG_HOME，规范中还有两个常用的变量：
    XDG_DATA_HOME：存储应用程序的数据文件（默认 ~/.local/share）
    XDG_CACHE_HOME：存储应用程序的缓存文件（默认 ~/.cache）


    mkdir -p ~/.config_ultra_py310
    export XDG_CONFIG_HOME=~/.config_ultra_py310
    它写进各自环境的激活脚本（更自动化）：

    ~/miniforge3/envs/py310/etc/conda/activate.d/ultra.sh

    export XDG_CONFIG_HOME=$HOME/.config_ultra_py310


    mkdir -p ~/.config_ultra_py310
    mkdir -p ~/miniforge3/envs/py310/etc/conda/activate.d

    cat > ~/miniforge3/envs/py310/etc/conda/activate.d/ultra.sh << 'EOF'
    export XDG_CONFIG_HOME="$HOME/.config_ultra_py310"
    EOF

    conda deactivate
    conda activate py310
    yolo settings

    以后每个环境都会写入各自的：

    ~/.config_ultra_py310/Ultralytics/settings.json

## 模型架构修改

1. 找添加模块的源码，并将其放到“ultralytics/nn/modules/add_module.py”

2. 在“ultralytics/nn/”中的task.py中导入文件，并将类名添加到解析里面去。

例如，在task.py中先导入：`from ultralytics.nn.modules.add_module import EMA`，接着在task.py中找到“parse_mode”函数，其中会有if m in (Classify, Conv, EMA)，在其中加入EMA，这是为了解析模块。

3. 在"ultralytics/cfg/models/v8/yolov8.yaml"配置文件里加入模块（注意参数个数），同时还要注意加了这层后，你的输出层要不要顺序加1
