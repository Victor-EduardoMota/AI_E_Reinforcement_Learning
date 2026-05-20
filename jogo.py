import pygame
import random
import torch
import torch.nn as nn
import os

episodios = 5000

gamma = 0.99
epsilon = 1.0

recompensa = 0
passou = False
altura = 700
largura = 800
x = 50
y = 400


tamanhox = 50
tamanhoy = 1000
obstaculo_x = 600
obstaculo_y = random.randint(0 + 200, altura - 50)
velocidade_obstaculo = 8

gravidade = 0.1
forca_pulo = -10
velocidade_y = 0

model = nn.Sequential(
    nn.Linear(4, 32),
    nn.ReLU(),
    nn.Linear(32,32),
    nn.ReLU(),
    nn.Linear(32, 8),
    nn.ReLU(),
    nn.Linear(8, 2)
)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = nn.MSELoss()

def escolher_acao(estado):

    if random.random() < epsilon:
        acao = random.randint(0, 1)

    else:
        with torch.no_grad():
            q_values = model(estado)

        acao = torch.argmax(q_values).item()

    return acao
    
def pontos(recomeco, passou, obstaculo_x):

    recompensa = 1

    if recomeco:
        recompensa -= 100

    if obstaculo_x < x and not passou:
        recompensa += 20
        passou = True

    if obstaculo_x > x:
        passou = False
    return recompensa, passou


def gerar_obstaculo(obstaculo_x, obstaculo_y, velocidade_obstaculo):
    obstaculo_x -= velocidade_obstaculo

    if obstaculo_x < -40:
        obstaculo_x = largura
        obstaculo_y = random.randint(0 + 200, altura - 50)
    
    return obstaculo_x, obstaculo_y

def recomecar(y, obstaculo_cima, obstaculo_baixo, player):
    if player.colliderect(obstaculo_cima) or player.colliderect(obstaculo_baixo) or y < 0  or y > largura - 50 :
        return True
    else:
        return False




for ep in range(episodios):
    morreu = False
    y = 400
    velocidade_y = 0
    gravidade = 0.5

    obstaculo_x = 600
    obstaculo_y = random.randint(200, altura - 50)
    while not morreu:
        estado = torch.tensor([
        y / altura,
        velocidade_y / 10,
        (obstaculo_x - x) / largura,
        obstaculo_y / altura
    ], dtype=torch.float32)
        
        acao = escolher_acao(estado)

        if acao == 1:
            gravidade = 0.1
            velocidade_y = forca_pulo
        
            
        
        velocidade_y += gravidade
        y += velocidade_y
        gravidade += 0.1

        obstaculo_x, obstaculo_y = gerar_obstaculo(obstaculo_x, obstaculo_y, velocidade_obstaculo)
        
        player = pygame.Rect(x, y, 50, 50)
        obstaculo_cima = pygame.Rect(obstaculo_x, obstaculo_y, tamanhox, tamanhoy)
        obstaculo_baixo = pygame.Rect(obstaculo_x, obstaculo_y - 1200, tamanhox, tamanhoy)


        recomeco = recomecar(y, obstaculo_cima, obstaculo_baixo, player)

        recompensa, passou = pontos(recomeco, passou, obstaculo_x)

        
            

        if recomeco:
            obstaculo_x = 600
            obstaculo_y = random.randint(200, altura - 50)
            gravidade = 0.1
            velocidade_y = 0
            morreu = True
            epsilon *= 0.999

            if epsilon < 0.05:
                epsilon = 0.05

        if ep % 100 == 0 and morreu:
                    os.system("cls")
                    print(ep)
                    print(epsilon)

        proximo_estado = torch.tensor([
        y / altura,
        velocidade_y / 10,
        (obstaculo_x - x) / largura,
        obstaculo_y / altura
    ], dtype=torch.float32)
        
        q_atual = model(estado)[acao]
        with torch.no_grad():
            max_q_futuro = torch.max(model(proximo_estado))

        if recomeco:
            target = torch.tensor(recompensa, dtype=torch.float32)

        else:
            target = recompensa + gamma * max_q_futuro

        loss = loss_fn(q_atual, target)
        optimizer.zero_grad()

        loss.backward()

        optimizer.step()

        

rodando = True
pygame.init()
tela = pygame.display.set_mode((largura, altura))
clock = pygame.time.Clock()

while rodando:
    clock.tick(25)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            rodando = False

    estado = torch.tensor([
    y / altura,
    velocidade_y / 10,
    (obstaculo_x - x) / largura,
    obstaculo_y / altura
], dtype=torch.float32)

    with torch.no_grad():
        q_values = model(estado)

    acao = torch.argmax(q_values).item()

    if acao == 1:
        gravidade = 0.1
        velocidade_y = forca_pulo
    
        
    
    velocidade_y += gravidade
    y += velocidade_y
    gravidade += 0.1

    obstaculo_x, obstaculo_y = gerar_obstaculo(obstaculo_x, obstaculo_y, velocidade_obstaculo)
    
    player = pygame.Rect(x, y, 50, 50)
    obstaculo_cima = pygame.Rect(obstaculo_x, obstaculo_y, tamanhox, tamanhoy)
    obstaculo_baixo = pygame.Rect(obstaculo_x, obstaculo_y - 1200, tamanhox, tamanhoy)


    recomeco = recomecar(y, obstaculo_cima, obstaculo_baixo, player)

    recompensa, passou = pontos(recomeco, passou, obstaculo_x)
    print(recompensa)

    if recomeco:
        obstaculo_x = 800
        y = 400
        gravidade = 0.1
        velocidade_y = 0

    tela.fill((0, 0, 0))
    pygame.draw.rect(tela, (0, 0, 255),player )
    pygame.draw.rect(tela, (0, 255, 0),obstaculo_cima  )
    pygame.draw.rect(tela, (0, 255, 255),obstaculo_baixo  )
    pygame.display.update()


