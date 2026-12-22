#include "game.h"

#include <algorithm>
#include <cmath>

namespace game {

const char* enemyStateName(EnemyState state) {
    switch (state) {
        case EnemyState::Idle: return "Idle";
        case EnemyState::Patrol: return "Patrol";
        case EnemyState::Chase: return "Chase";
        case EnemyState::Attack: return "Attack";
    }
    return "Unknown";
}

AABB makeAABB(Vec2 pos, float scale) {
    const float half = 0.5f * scale;
    return {{pos.x - half, pos.y - half}, {pos.x + half, pos.y + half}};
}

bool overlaps(const AABB& a, const AABB& b) {
    return a.min.x < b.max.x && a.max.x > b.min.x &&
           a.min.y < b.max.y && a.max.y > b.min.y;
}

float distance(Vec2 a, Vec2 b) {
    const float dx = a.x - b.x;
    const float dy = a.y - b.y;
    return std::sqrt(dx * dx + dy * dy);
}

void keepInsideView(Entity& entity, const ViewBounds& bounds, bool rotating, bool bounce) {
    const float halfSprite = 0.5f * entity.baseScale * (rotating ? kSqrt2 : 1.0f);
    const float maxX = std::max(0.0f, bounds.halfWidth - halfSprite);
    const float maxY = std::max(0.0f, bounds.halfHeight - halfSprite);

    if (entity.pos.x < -maxX) {
        entity.pos.x = -maxX;
        if (bounce) entity.vel.x = std::fabs(entity.vel.x);
    } else if (entity.pos.x > maxX) {
        entity.pos.x = maxX;
        if (bounce) entity.vel.x = -std::fabs(entity.vel.x);
    }
    if (entity.pos.y < -maxY) {
        entity.pos.y = -maxY;
        if (bounce) entity.vel.y = std::fabs(entity.vel.y);
    } else if (entity.pos.y > maxY) {
        entity.pos.y = maxY;
        if (bounce) entity.vel.y = -std::fabs(entity.vel.y);
    }
}

namespace {

// Walk back to the patrol segment [left, right] at y = home.y, then move back and forth.
void updatePatrol(Entity& enemy, const ViewBounds& bounds, float dt) {
    const float halfSprite = 0.5f * enemy.baseScale * kSqrt2;
    const float maxX = std::max(0.0f, bounds.halfWidth - halfSprite);
    const float maxY = std::max(0.0f, bounds.halfHeight - halfSprite);

    // Home must stay valid even after the window shrinks.
    const float homeX = std::clamp(enemy.home.x, -maxX, maxX);
    const float homeY = std::clamp(enemy.home.y, -maxY, maxY);
    const float left = std::max(-maxX, homeX - enemy.patrolRange);
    const float right = std::min(maxX, homeX + enemy.patrolRange);

    // Returned from Chase/Attack: head back to the closest point on the patrol lane first.
    if (enemy.pos.x < left || enemy.pos.x > right ||
        std::fabs(enemy.pos.y - homeY) > 0.001f) {
        const float targetX = std::clamp(enemy.pos.x, left, right);
        const float dx = targetX - enemy.pos.x;
        const float dy = homeY - enemy.pos.y;
        const float len = std::sqrt(dx * dx + dy * dy);
        if (len > 0.0001f) {
            const float speed = enemy.patrolSpeed;
            const float step = std::min(speed * dt, len);
            enemy.vel = {dx / len * speed, dy / len * speed};
            enemy.pos.x += dx / len * step;
            enemy.pos.y += dy / len * step;
        } else {
            enemy.vel = {0.0f, 0.0f};
        }
        return;
    }

    // On the lane: move back and forth between left and right.
    if (enemy.patrolDir == 0.0f) {
        enemy.patrolDir = 1.0f;
    }
    if (enemy.pos.x <= left + 0.0001f) {
        enemy.patrolDir = 1.0f;
    } else if (enemy.pos.x >= right - 0.0001f) {
        enemy.patrolDir = -1.0f;
    }

    float nextX = enemy.pos.x + enemy.patrolDir * enemy.patrolSpeed * dt;
    if (nextX < left) {
        nextX = left;
        enemy.patrolDir = 1.0f;
    } else if (nextX > right) {
        nextX = right;
        enemy.patrolDir = -1.0f;
    }
    enemy.pos.x = nextX;
    enemy.pos.y = homeY;
    enemy.vel = {enemy.patrolDir * enemy.patrolSpeed, 0.0f};
}

void updateChase(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    const float dx = playerPos.x - enemy.pos.x;
    const float dy = playerPos.y - enemy.pos.y;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len > 0.0001f) {
        enemy.vel = {dx / len * enemy.chaseSpeed, dy / len * enemy.chaseSpeed};
        enemy.pos.x += enemy.vel.x * dt;
        enemy.pos.y += enemy.vel.y * dt;
    }
    keepInsideView(enemy, bounds, true, false);
}

// Movement / scale behaviour of the current state (no stateTime/rot increment here).
void runStateBehavior(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    switch (enemy.state) {
        case EnemyState::Idle:
            enemy.vel = {0.0f, 0.0f};
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Patrol:
            updatePatrol(enemy, bounds, dt);
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Chase:
            updateChase(enemy, playerPos, bounds, dt);
            enemy.scale = enemy.baseScale;
            break;
        case EnemyState::Attack:
            // Stop and pulse the scale so Attack is clearly visible without UI.
            enemy.vel = {0.0f, 0.0f};
            enemy.scale = enemy.baseScale * (1.0f + 0.10f * std::sin(enemy.stateTime * 18.0f));
            break;
    }
}

}  // namespace

EnemyState fsmNextState(const Entity& enemy, Vec2 playerPos) {
    const float dist = distance(enemy.pos, playerPos);

    // Transitions: distance first, then time spent in the current state.
    switch (enemy.state) {
        case EnemyState::Idle:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist <= enemy.detectRadius) return EnemyState::Chase;
            if (enemy.stateTime >= enemy.idleDuration) return EnemyState::Patrol;
            return EnemyState::Idle;
        case EnemyState::Patrol:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist <= enemy.detectRadius) return EnemyState::Chase;
            return EnemyState::Patrol;
        case EnemyState::Chase:
            if (dist <= enemy.attackRadius) return EnemyState::Attack;
            if (dist > enemy.detectRadius) return EnemyState::Patrol;
            return EnemyState::Chase;
        case EnemyState::Attack:
            if (dist > enemy.detectRadius) return EnemyState::Patrol;
            if (dist > enemy.attackRadius) return EnemyState::Chase;
            return EnemyState::Attack;
    }
    return enemy.state;
}

void setEnemyState(Entity& enemy, EnemyState next) {
    if (enemy.state == next) {
        return;
    }
    enemy.state = next;
    enemy.stateTime = 0.0f;
    if (next != EnemyState::Attack) {
        enemy.scale = enemy.baseScale;  // stop the attack pulse when leaving Attack
    }
}

void updateEnemyBehavior(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    enemy.stateTime += dt;
    enemy.rot += enemy.rotSpeed * dt;
    runStateBehavior(enemy, playerPos, bounds, dt);
}

void updateEnemy(Entity& enemy, Vec2 playerPos, const ViewBounds& bounds, float dt) {
    enemy.stateTime += dt;
    enemy.rot += enemy.rotSpeed * dt;
    setEnemyState(enemy, fsmNextState(enemy, playerPos));
    runStateBehavior(enemy, playerPos, bounds, dt);
}

}  // namespace game
