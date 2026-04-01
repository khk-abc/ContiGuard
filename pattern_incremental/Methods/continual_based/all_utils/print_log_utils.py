import sys

# 自定义类来重定向标准输出
class Logger:
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, 'a')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        # This flush method is needed for compatibility with Python 3
        self.terminal.flush()
        self.log.flush()


if __name__=="__main__":
    # 重定向标准输出到日志文件
    sys.stdout = Logger('./debug_output.log')

    # 示例程序中的print语句
    print("Hello, world!")
    print("This will be logged to the file as well as printed on the screen.")

    # # 恢复标准输出（可选）
    # sys.stdout = sys.__stdout__

    # 示例继续
    print("This will only be printed on the screen, not logged.")
