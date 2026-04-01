#!/bin/bash

PROGRAM="python main.py --seed 42 --task clues_single_turn --model_type qwen3_8b --port 8010 --frequency_penalty 0.2"
LOG_FILE="running_2_clues_single_turn.log"

while true   # 无限循环
flag=`ps -aux |grep "$PROGRAM" |grep -v "grep" |wc -l`
do
        if [[ $flag -eq 0 ]]   # 判断进程数如果等于0，则启动httpd
        then
                $PROGRAM   # 启动
                echo `date` - "Apache restart" >> $LOG_FILE   # 将重启时间写入自定义的日志文件
        else
                echo "Apache is running..." >> /dev/null
        fi
        sleep 30s  # 延迟30秒后进入下次循环
done