import torch
from tqdm import tqdm
from sklearn.cluster import KMeans
from torch.utils.data import DataLoader
import numpy as np

from .utils import to_cuda

def get_one_task_memory_select(args,current_t,cl_dataset,memory_size,model_old=None,method='random'):
    xtrain = cl_dataset[current_t]['train']['input']
    ytrain = cl_dataset[current_t]['train']['label']

    if method=='random':
        index = torch.randint(0,ytrain.shape[0],(memory_size,))

        memory_x = {key:value[index] for key,value in xtrain.items()}
        memory_y = ytrain[index]
        memory_images=None
        if args.use_images:
            imagestrain = cl_dataset[current_t]['train']['images']
            if args.image_encoder=='conv':
                memory_images = imagestrain[index]
            else:
                memory_images = {key:imagestrain[key][index] for key in imagestrain}

        return memory_x,memory_y,memory_images

    elif method=='kmeans':
        model_old.eval()
        hiddens=[]

        r = np.arange(ytrain.size(0))
        r = torch.LongTensor(r)
        batch_size=64
        for idx, i in enumerate(range(0, len(r), batch_size)):
            if i + batch_size <= len(r):
                b = r[i:i + batch_size]
            else:
                b = r[i:]

            batch_inputs = {key: xtrain[key][b] for key in xtrain}
            batch_inputs = to_cuda(batch_inputs, device='cuda:0')

            batch_images=None
            if args.use_images:
                imagestrain = cl_dataset[current_t]['train']['images']
                batch_images = {key: imagestrain[key][b] for key in imagestrain} \
                    if args.image_encoder in ['resnet','vit'] else imagestrain[b]
                batch_images = to_cuda(batch_images,device='cuda:0')

            with torch.no_grad():
                hidden = model_old.get_hidden(inputs=batch_inputs,images=batch_images)
                hiddens.append(hidden.cpu().numpy())

        hiddens = np.concatenate(hiddens, axis=0)
        kmeans = KMeans(n_clusters=memory_size, random_state=0, n_init=memory_size)
        # kmeans = KMeans(n_clusters=memory_size, random_state=0)
        distances = kmeans.fit_transform(hiddens)  # [total_num,memory_size]

        index = distances.argmin(axis=0)

        memory_x = {key: value[index] for key, value in xtrain.items()}
        memory_y = ytrain[index]
        memory_images = None
        if args.use_images:
            imagestrain = cl_dataset[current_t]['train']['images']
            if args.image_encoder=='conv':
                memory_images = imagestrain[index]
            else:
                memory_images = {key:imagestrain[key][index] for key in imagestrain}

        return memory_x,memory_y,memory_images



def get_all_task_memory_select(args,current_t,cl_dataset,memory_size,model_olds=None,method='random'):
    all_memory_x, all_memory_y, all_memory_images = [],[],[]
    t_wise_memory_x,t_wise_memory_y, t_wise_memory_images = {},{},{}
    for t in range(current_t):
        memory_x, memory_y, memory_images = get_one_task_memory_select(
            args=args,
            current_t=t,
            cl_dataset=cl_dataset,
            memory_size=memory_size,
            model_old=model_olds[t],
            method=method
        )

        all_memory_x.append(memory_x)
        t_wise_memory_x[t]=memory_x

        all_memory_y.append(memory_y)
        t_wise_memory_y[t]=memory_y

        if memory_images is not None:
            all_memory_images.append(memory_images)
            t_wise_memory_images[t]=memory_images
        else:
            all_memory_images=None
            t_wise_memory_images=None

    input_keys = all_memory_x[0].keys()
    all_memory_x={key:[item[key] for item in all_memory_x] for key in input_keys}
    all_memory_x={key:torch.cat(all_memory_x[key],dim=0) for key in all_memory_x}

    all_memory_y = torch.cat(all_memory_y,dim=0)

    if all_memory_images is not None:
        if args.image_encoder == 'conv':
            all_memory_images=torch.cat(all_memory_images,dim=0)
        else:
            images_keys = all_memory_images[0].keys()
            all_memory_images = {key: [item[key] for item in all_memory_images] for key in images_keys}
            all_memory_images = {key: torch.cat(all_memory_images[key], dim=0) for key in all_memory_images}

    return all_memory_x,all_memory_y,all_memory_images,t_wise_memory_x,t_wise_memory_y, t_wise_memory_images