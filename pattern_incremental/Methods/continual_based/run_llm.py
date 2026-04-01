import os
import random
import sys

root_path = os.path.dirname(os.getcwd())
print(root_path)
sys.path.append(root_path)

os.environ['TOKENIZERS_PARALLELISM']='true'

import argparse, time
import numpy as np
import torch
from all_utils import utils, memory_utils, print_log_utils
from collections import defaultdict

import json
from datetime import datetime

import importlib

import os
from dataloaders import dataloader_llm as dataloader
from torch.utils.data import DataLoader

import pytorch_lightning as pl

from importlib import import_module

tstart = time.time()
tstart_now = datetime.now()
tstart_formatted_time = tstart_now.strftime('%Y%m%d:%H:%M:%S')


####################### 1、函数定义 #######################
def get_args():
    # Arguments
    parser = argparse.ArgumentParser(description='run llm')
    parser.add_argument('--seed', type=int, default=0, help='(default=%(default)d)')
    parser.add_argument('--experiment', default='first_debug', type=str, required=False,
                        help='(default=%(default)s)')
    parser.add_argument('--approach', type=str, required=True,
                        help='(default=%(default)s)')
    parser.add_argument("--network", default='mlp', type=str, required=False,
                        choices=['mlp', 'moev1'],
                        help='(default=%(default)s)')
    parser.add_argument('--output', default='', type=str, required=False, help='(default=%(default)s)')
    parser.add_argument('--nepochs', default=35, type=int, required=False, help='(default=%(default)d)')
    parser.add_argument('--lr', default=2e-5, type=float, required=False, help='(default=%(default)f)')
    parser.add_argument('--classifier_lr', default=5e-5, type=float, required=False, help='(default=%(default)f)')
    parser.add_argument('--lr_min', default=1e-6, type=float, required=False, help='(default=%(default)f)')
    parser.add_argument('--lr_factor', default=3, type=float, required=False, help='(default=%(default)f)')
    parser.add_argument('--data_version', type=str, default="balanced_split_v1", help='数据版本')
    parser.add_argument('--pert_version', type=str, default="patter_wise_pert_datasets_v1", help='数据版本')
    parser.add_argument('--encoder', default='bert-base-uncased', type=str, help="文本编码器")
    parser.add_argument('--ordered', default='raw_order', choices=['raw_order',
                                                                   'order_reverse',
                                                                   'order_random_in_class',
                                                                   'order_random_insert_cross_class'
                                                                   ],
                        type=str, help="顺序,")
    parser.add_argument('--memory_size', default=5, type=int, help="记忆样本,")
    parser.add_argument('--memory_all', default=False, action='store_true', help="是否每个任务记忆样本,")
    parser.add_argument('--batch_size', default=32, type=int, help="batch_size,")
    parser.add_argument('--memory_train_freq', default=3, type=int, help="memory_train_freq,")
    parser.add_argument('--use_org_loss', default=False, action='store_true', help="use_org_loss,")
    parser.add_argument('--use_kl_loss', default=False, action='store_true', help="use_kl_loss,")
    parser.add_argument('--use_constrast', default=False, action='store_true', help="use_constrast,")
    parser.add_argument('--memory_method', default='kmeans', type=str, help="memory_method,")
    parser.add_argument('--num_experts', default=10, type=int, help="num experts of experts,")
    parser.add_argument('--memory_repeat', default=6, type=int, help="combined repeat num of memory samples,")
    parser.add_argument('--prompt_version', default='prompts_v6', type=str, help="prompt_version,")
    parser.add_argument('--encoder_type', default='bert', type=str, help="used encoder type to encoder llm features,")
    parser.add_argument('--use_llm_feature', default=False, action='store_true', help="whether to use llm features,")
    parser.add_argument('--detach_llm', default=False, action='store_true', help="whether to detach llm features,")
    parser.add_argument('--deepcopy_llm', default=False, action='store_true',
                        help="whether to deepcopy a new model for llm feature,")
    parser.add_argument('--llm_type', default="gpt3.5", type=str, help="type of used llm")
    # parser.add_argument('--llm_cls', default=True, action="store_true",
    #                     help="whether to classify based on llm features")
    parser.add_argument('--common_transfer', default=False, action="store_true",
                        help="whether to use common transfer module between moments.")
    parser.add_argument('--sep_transfer', default=False, action="store_true",
                        help="whether to use seperate transfer module between moments.")
    parser.add_argument('--rewrite', default=False, action="store_true", help="whether to rewrite the pre-saved files.")
    parser.add_argument('--use_each_task', default=False, action="store_true",
                        help="whether to use each task information of llm.")
    parser.add_argument('--use_cross_task', default=False, action="store_true",
                        help="whether to use cross task information of llm.")
    parser.add_argument('--llm_label_align', default=False, action="store_true",
                        help="whether to align the label between llm and sample.")
    parser.add_argument('--align_hidden_states', default=False, action="store_true",
                        help="whether to align the hidden states between llm and sample.")
    parser.add_argument('--hidden_states_transfer', default=False, action="store_true",
                        help="whether to align the hidden states between llm and sample via transfer.")
    parser.add_argument('--mi_alpha', default=5, type=float, help='the weight of mi loss')
    parser.add_argument('--lr_patience', default=5, type=float, help='lr_patience')
    parser.add_argument('--patience', default=5, type=float, help='patience')
    parser.add_argument('--transfer_alpha', default=5, type=float, help='the weight of transfer cl loss')
    parser.add_argument('--kl_alpha', default=5, type=float, help='the weight of replay kl loss')
    parser.add_argument('--hidden_alpha', default=0.3, type=float, help='the weight of aligning hidden states')
    parser.add_argument('--diff_weights', default=False, action='store_true',
                        help='whether to use different weights when align hidden states')
    parser.add_argument('--kl_states', default=False, action='store_true', help='whether to use kl states')
    parser.add_argument('--kl_samples', default=False, action='store_true', help='whether to kl distribution between batch samples')
    parser.add_argument('--llm_train_freq', default=1, type=int, help="llm_train_freq,")
    parser.add_argument('--llm_max_length', default=360, type=int, help="llm_max_length,")
    parser.add_argument('--max_length', default=360, type=int, help="max_length,")
    parser.add_argument('--clipgrad', default=100, type=float, help="clipgrad,")
    parser.add_argument('--combine_alpha', default=0.5, type=float, help='the weight of features of slm')
    parser.add_argument('--slm_cls', default=False, action='store_true', help='whether to extra cls with sample')
    parser.add_argument('--slm_cls_alpha', default=1.0, type=float, help='the weight of sample cls')
    parser.add_argument('--llm_cls', default=False, action='store_true', help='whether to extra cls with llm')
    parser.add_argument('--llm_cls_alpha', default=1.0, type=float, help='the weight of llm cls')
    parser.add_argument('--llm_kl', default=False, action='store_true', help='whether to kl llm')
    parser.add_argument('--task_kl', default=False, action='store_true', help='whether to kl task')
    parser.add_argument('--combine_kl', default=False, action='store_true', help='whether to kl combine')
    parser.add_argument('--each_task_alpha', default=0.1, type=float, help='the weight of each task features')
    parser.add_argument('--cross_task_alpha', default=0.1, type=float, help='the weight of cross task features')
    parser.add_argument('--shap_freq', default=100000000, type=int, help="shap_freq,")
    parser.add_argument('--use_shap_loss', default=False, action='store_true', help="use_shap_loss,")
    parser.add_argument('--wise_shap_loss', default=False, action='store_true', help="use_shap_loss with wise mask,")
    parser.add_argument('--overlap_shap_loss', default=False, action='store_true',
                        help="use_shap_loss with overlap mask,")
    parser.add_argument('--llm_important', default=False, action='store_true', help="whether replay important llm features again,")
    parser.add_argument('--replay_loss', default=False, action='store_true', help="whether replay features,")
    parser.add_argument("--task_prompt_version",default=1,type=int,help="the version of prompt to generate task information")


    parser.add_argument('--max_mi', default=False, action='store_true', help='whether to max mi')
    parser.add_argument('--use_gan', default=False, action='store_true', help='whether to use gan to generate llm features')
    parser.add_argument('--gan_import', default=False, action='store_true', help='whether to use gan based on important features')
    parser.add_argument('--sparse_llm_fea', default=False, action='store_true', help='whether to sparse llm features')
    parser.add_argument('--normalize_feas', default=False, action='store_true', help='whether to normalize features')
    parser.add_argument('--use_base_llm', default=False, action='store_true', help='whether to use base llm features')
    parser.add_argument("--gan_epoch", default=1, type=int, help="the epoch to train gan")
    parser.add_argument("--train_gan_epoch", default=100, type=int, help="the epochs to train gan")

    parser.add_argument("--supervision_alpha", default=0.05, type=float, help="the weight of self supervision loss")
    parser.add_argument("--self_supervision", default=False, action='store_true', help="whether to use self supervision")

    parser.add_argument("--decouple", default=False, action='store_true', help="whether to use decouple")
    parser.add_argument("--decouple_alpha", default=0.3, type=float, help="the weight of decouple loss")

    parser.add_argument("--uncertain_weighted", default=False, action='store_true', help="whether to use uncertain weighted loss")

    parser.add_argument("--learn_combine_alpha", default=False, action='store_true', help="whether to learn_combine_alpha")

    parser.add_argument('--combine_method', default="vanilla", type=str, help="the method to combine features")

    parser.add_argument('--merge_freq', default=3, type=int, help="merge_freq,")

    parser.add_argument("--replay_memory", default=False, action='store_true',
                        help="whether to replay memory during training epoch")

    parser.add_argument('--unlearn_alpha', default=1.0, type=float, help='the weight of unlearn non-important features')

    parser.add_argument('--kl_method', default="sim", type=str, help="the method to kl features")

    parser.add_argument('--emd_alpha', default=0., type=float, help='the weight of emd loss')

    parser.add_argument('--mask_p', default=0.5, type=float, help='the mask probbility of nonimportant features')

    parser.add_argument("--save_ckpt", default=False, action='store_true', help="whether to save best pth")

    parser.add_argument("--not_use_more", default=False, action='store_true', help="whether to learn with more discriminative features")
    parser.add_argument("--not_use_less", default=False, action='store_true', help="whether to learn with less discriminative features")

    parser.add_argument('--abbr_method', default='ig', choices=['ig', 'shap', 'lift', 'liftshap'], type=str,
                        help="归因方法,")

    parser.add_argument('--sample_rate', default=1.0, type=float,help="训练数据采样率,")

    args = parser.parse_args()

    return args


def get_task_orders(args):
    with open("./different_orders.json", 'r', encoding='utf-8') as f:
        orders = json.load(f)
    if args.ordered is not None:
        ordered_tasks = orders[args.ordered]
    else:
        ordered_tasks = ['insert', 'repeat', 'swap', 'remove', 'homoglyph', 'maskword', 'abbr', 'authorize',
                         'distractor']

    return ordered_tasks


def get_output_dir(args, configs):
    args.output = f"""./ckpts_pure/{args.pert_version}/debug_{args.data_version}/{args.experiment}"""

    args.output = f"""{args.output}/{"_".join(configs['ordered_tasks'])}/{configs['bert_path'].split('/')[-1]}/"""

    if args.use_llm_feature:
        args.output = os.path.join(args.output, args.llm_type)

    args.output = f"""{args.output}""" + f"{args.network}_{args.approach}_{args.seed}" + '.txt'

    if not os.path.exists(os.path.dirname(args.output)):
        os.makedirs(os.path.dirname(args.output))


def get_approach(args):
    try:
        approach = import_module('approaches.' + args.approach)
        print(f"warning: import {args.approach} module!")
    except:
        raise NotImplementedError

    return approach


def get_network(args):
    if args.network == 'mlp':
        from models import NaiveDetector as network
    elif args.network == 'moev1':
        from models import MoEDetector_v1 as network
    else:
        raise NotImplementedError

    return network


####################################################################################

from pprint import pprint


def run(args, configs):
    ############################# 2、参数设置及保存 #######################################
    # 输出到屏幕也保存到文件
    get_output_dir(args=args, configs=configs)
    sys.stdout = print_log_utils.Logger(args.output.replace('.txt', '_logging.log'))

    print("#"*50)
    print(f"**************{tstart_formatted_time}*************")
    # 获取命令行参数
    arguments = sys.argv
    # 打印脚本名和所有参数
    print(" ".join(arguments))
    print("#" * 50)

    llm_maper = {
        "llama3-8b": "llama3-8b-instruct",
        "gpt3.5": "gpt-3.5-turbo-0125",
        "qwen-3b":"qwen2.5-3b-instruct",
        "4omini":"gpt-4o-mini",
        "qwen3_8b":"qwen3_8b",
        "qwen3_06b":"qwen3_06b",
        "qwen3_17b":"qwen3_17b",
    }
    args.llm_type = llm_maper[args.llm_type]

    print('=' * 100)
    # print('Arguments =')
    # pprint(configs)

    with open(args.output.replace('.txt', '_configs.json'), 'w', encoding='utf-8') as f:
        json.dump(configs, f, ensure_ascii=False, indent=2)

    # Seed
    utils.set_seed(args.seed)
    pl.seed_everything(args.seed)
    ####################################################################################

    ############################# 3、方法、模型初始化，读取数据 ######################################
    print('Load data...')
    fetcher = dataloader.DataFetcher(
        all_data_root_path=f"/home/kanghankun/project/llm_for_continual/pattern_incremental/Datasets/{args.pert_version}",
        data_version=args.data_version,
        llm_feature_root_path=f'/home/kanghankun/project/llm_for_continual/{args.pert_version}',
        prompt_version=args.prompt_version,
        encoder_type=args.encoder_type,
        llm_type=args.llm_type,
        order="_".join(args.ordered_tasks)
    )

    load_pre_saved = f"""./pre_saved/{args.pert_version}/{args.data_version}/{args.prompt_version}/{"_".join(args.ordered_tasks)}/{args.llm_type}_{args.encoder_type}""" \
        if args.prompt_version in ['prompt_multiturn_talking','prompt_multiturn_talking_4'] \
        else f"./pre_saved/{args.pert_version}/{args.data_version}/{args.prompt_version}/{args.llm_type}_{args.encoder_type}"

    print(f"warning: 使用{load_pre_saved}")
    cl_dataset, taskcla = fetcher.get(
        configs=configs,
        load_pre_saved=load_pre_saved,
        rewrite=args.rewrite
    )
    print('Task info =', args.ordered_tasks)

    # Inits
    print('Inits...')
    approach = get_approach(args=args)
    network = get_network(args=args)
    net = network.Net(configs=configs, taskcla=taskcla).to(configs["device"])
    # utils.print_model_report(net)

    appr = approach.Appr(model=net, configs=configs)

    # utils.print_optimizer_config(appr.optimizer)
    print('-' * 100)
    ###################################################################################

    ################################ 4、开始训练 ################################
    # Loop tasks
    acc = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    f1 = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    precision = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    recall = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    lss = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)

    slm_acc = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    generated_acc = np.zeros((len(taskcla), len(taskcla)), dtype=np.float32)
    for t, ncla in taskcla:
        print('*' * 100)
        print('Task {:2d} ({:s})'.format(t, cl_dataset[t]['name']))
        print('*' * 100)

        if args.approach == 'joint' or args.approach == 'joint_multi':
            if t == 0:
                xtrain = cl_dataset[t]['train']['input']
                ytrain = cl_dataset[t]['train']['label']
                llm_train_input = cl_dataset[t]['train']['llm_input']

                xvalid = cl_dataset[t]['valid']['input']
                yvalid = cl_dataset[t]['valid']['label']
                llm_valid_input = cl_dataset[t]['valid']['llm_input']

                tasks_train = [t for _ in range(len(xtrain))]
                tasks_valid = [t for _ in range(len(xvalid))]

                task = t
            else:
                xtrain = xtrain + cl_dataset[t]['train']['input']
                ytrain = ytrain + cl_dataset[t]['train']['label']
                llm_train_input = llm_train_input + cl_dataset[t]['train']['llm_input']

                xvalid = xvalid + cl_dataset[t]['valid']['input']
                yvalid = yvalid + cl_dataset[t]['valid']['label']
                llm_valid_input = llm_valid_input + cl_dataset[t]['valid']['llm_input']

                tasks_train = tasks_train + [t for _ in range(len(cl_dataset[t]['train']['input']))]
                tasks_valid = tasks_valid + [t for _ in range(len(cl_dataset[t]['valid']['input']))]

                task = t

        elif args.approach == 'stream' or args.approach == 'stream_multi':
            xtrain = cl_dataset[t]['train']['input']
            ytrain = cl_dataset[t]['train']['label']
            llm_train_input = cl_dataset[t]['train']['llm_input']

            xvalid = cl_dataset[t]['valid']['input']
            yvalid = cl_dataset[t]['valid']['label']
            llm_valid_input = cl_dataset[t]['valid']['llm_input']

            tasks_train = [t for _ in range(len(xtrain))]
            tasks_valid = [t for _ in range(len(xvalid))]

            task = t
        else:
            # Get data
            xtrain = cl_dataset[t]['train']['input']
            ytrain = cl_dataset[t]['train']['label']
            llm_train_input = cl_dataset[t]['train']['llm_input']

            # TODO: down sample to explore the performance changing when there are less samples.
            if args.sample_rate!=1.0:
                samples_number = int(len(xtrain)*args.sample_rate)
                samples_index = random.sample(list(range(len(xtrain))),k=samples_number)
                xtrain = [item for idx,item in enumerate(xtrain) if idx in samples_index]
                ytrain = [item for idx,item in enumerate(ytrain) if idx in samples_index]
                llm_train_input = [item for idx,item in enumerate(llm_train_input) if idx in samples_index]

            xvalid = cl_dataset[t]['valid']['input']
            yvalid = cl_dataset[t]['valid']['label']
            llm_valid_input = cl_dataset[t]['valid']['llm_input']

            tasks_train = [t for _ in range(len(xtrain))]
            tasks_valid = [t for _ in range(len(xvalid))]

            task = t

        # Train
        train_dataset = dataloader.ForrunDataset(xdatas=xtrain, ydatas=ytrain,
                                                 tasks=tasks_train,
                                                 # tasks=[t for _ in range(len(xtrain))],
                                                 # llm_features=llm_train,
                                                 llm_features=None,
                                                 llm_input=llm_train_input
                                                 )
        train_loader = DataLoader(
            dataset=train_dataset,
            shuffle=True,
            drop_last=False,
            batch_size=configs['batch_size'],
            collate_fn=lambda x: dataloader.collate_fn(x, device=configs["device"]),
            num_workers=0,
        )

        valid_dataset = dataloader.ForrunDataset(xdatas=xvalid, ydatas=yvalid,
                                                 tasks=tasks_valid,
                                                 # tasks=[t for _ in range(len(xvalid))],
                                                 # llm_features=llm_valid,
                                                 llm_features=None,
                                                 llm_input=llm_valid_input
                                                 )
        valid_loader = DataLoader(
            dataset=valid_dataset,
            shuffle=False,
            drop_last=False,
            batch_size=configs['batch_size'],
            collate_fn=lambda x: dataloader.collate_fn(x, device=configs["device"]),
            num_workers=0
        )

        appr.train(current_t=task, train_loader=train_loader, valid_loader=valid_loader)

        print('-' * 100)

        # Test
        for u in range(t + 1):
            xtest = cl_dataset[u]['test']['input']
            ytest = cl_dataset[u]['test']['label']
            llm_test = cl_dataset[u]['test']['llm_feature']
            llm_test_input = cl_dataset[u]['test']['llm_input']

            test_dataset = dataloader.ForrunDataset(xdatas=xtest, ydatas=ytest,
                                                    tasks=[u for _ in range(len(xtest))],
                                                    # llm_features=llm_test,
                                                    llm_features=None,
                                                    llm_input=llm_test_input
                                                    )
            test_loader = DataLoader(
                dataset=test_dataset,
                shuffle=False,
                drop_last=False,
                batch_size=configs['batch_size'],
                collate_fn=lambda x: dataloader.collate_fn(x, device=configs["device"]),
                num_workers=0
            )

            test_metrics = appr.test(current_t=u, test_loader=test_loader)
            print(
                '>>> Test on task {:2d} - {:15s}: loss={:.3f}, acc={:5.3f}% <<<'.format(
                    u,
                    cl_dataset[u]['name'],
                    test_metrics['loss'],
                    100 * test_metrics['acc'],
                ))

            acc[t, u] = test_metrics['acc']
            slm_acc[t, u] = test_metrics['slm_acc']
            generated_acc[t, u] = test_metrics.get("generated_acc", 0.)

            lss[t, u] = test_metrics['loss']
            f1[t, u] = test_metrics['f1']
            precision[t, u] = test_metrics['precision']
            recall[t, u] = test_metrics['recall']


        if args.save_ckpt:
            # save model
            torch.save(appr.model.state_dict(),
                       os.path.join(args.output.replace('.txt', f"_{cl_dataset[t]['name']}_best.pth")))

            if hasattr(appr,"each_task_transfer"):
                if appr.each_task_transfer is not None:
                    torch.save(appr.each_task_transfer.state_dict(),
                               os.path.join(args.output.replace('.txt', f"_{cl_dataset[t]['name']}_each_task_transfer_best.pth")))


        # Save
        print('Save at ' + args.output)
        if not os.path.exists(os.path.dirname(args.output)):
            os.makedirs(os.path.dirname(args.output))

        np.savetxt(args.output.replace(".txt", "_acc.txt"), X=acc, fmt='%.4f')
        np.savetxt(args.output.replace(".txt", "_slm_acc.txt"), X=slm_acc, fmt='%.4f')
        np.savetxt(args.output.replace(".txt", "_generated_acc.txt"), X=generated_acc, fmt='%.4f')
        np.savetxt(args.output.replace(".txt", "_f1.txt"), X=f1, fmt='%.4f')
        np.savetxt(args.output.replace(".txt", "_precision.txt"), X=precision, fmt='%.4f')
        np.savetxt(args.output.replace(".txt", "_recall.txt"), X=recall, fmt='%.4f')

    print("acc: ", acc)
    print("f1: ", f1)
    print("precision: ", precision)
    print("recall: ", recall)

    now = datetime.now()
    formatted_time = now.strftime('%Y%m%d:%H:%M:%S')
    for marker in ["_acc.txt", "_f1.txt", "_precision.txt", "_recall.txt"]:
        file = args.output.replace(".txt", marker)
        with open(file, 'a', encoding='utf-8') as f:
            f.write("-" * 20 + formatted_time + "-" * 20 + "\n")
            f.write("-" * 30 + "-" * 30 + "\n")

    # Done
    print('*' * 100)
    print('Accuracies =')
    for i in range(acc.shape[0]):
        print('\t', end='')
        for j in range(acc.shape[1]):
            print('{:5.1f}% '.format(100 * acc[i, j]), end='')
        print()
    print('*' * 100)

    print("Average acc:", acc[-1].mean())
    print("Average slm acc:", slm_acc[-1].mean())
    print("Average generated acc:", generated_acc[-1].mean())


    print("changing acc:", [acc[idx].sum()/(idx+1) for idx in range(9)])
    print("changing slm acc:", [slm_acc[idx].sum()/(idx+1) for idx in range(9)])
    print("changing generated acc:", [generated_acc[idx].sum()/(idx+1) for idx in range(9)])
    print('Done!')

    print('[Elapsed time = {:.1f} h]'.format((time.time() - tstart) / (60 * 60)))

    print("-" * 20 + formatted_time + "-" * 20)

    average_acc = acc[-1].mean()

    return average_acc


def exp():
    args = get_args()
    ordered_tasks = get_task_orders(args=args)
    args.ordered_tasks = ordered_tasks
    encoder_mapper = {
        "bert-base-uncased": "/home/kanghankun/project/pretrained_models/bert-base-uncased",
        "bert-large-uncased": "/home/kanghankun/project/pretrained_models/bert-large-uncased"
    }
    configs = {
        "max_length": args.max_length,
        "bert_path": encoder_mapper[args.encoder],
        "batch_size": args.batch_size,
        "device": "cuda:0",
        "ordered_tasks": ordered_tasks,
        "lr": args.lr,
        "classifier_lr": args.classifier_lr,
        "drop_p": 0.5,
        "fea_dim": 768,
        "patience": args.patience,
        "lr_patience": args.lr_patience,
        "nepochs": args.nepochs,
        "clipgrad": args.clipgrad,
        "lr_factor": args.lr_factor,
        "lr_min": args.lr_min,
        "memory_train_freq": args.memory_train_freq,
        "memory_repeat": args.memory_repeat,
        "use_shap_loss": args.use_shap_loss,
        "memory_method": args.memory_method,
        "use_org_loss": args.use_org_loss,
        "use_kl_loss": args.use_kl_loss,
        "use_constrast": args.use_constrast,
        "shap_freq": args.shap_freq,
        "num_experts": args.num_experts
    }
    configs.update(vars(args))

    run(args=args, configs=configs)


if __name__ == "__main__":
    exp()
