function result = three_body_simulation(presetName, opts)
%THREE_BODY_SIMULATION Simulate the planar three-body problem.
%   RESULT = THREE_BODY_SIMULATION(PRESETNAME, OPTS) runs a 2D Newtonian
%   three-body simulation using one of several well-known initial
%   conditions, or random initial conditions.
%
%   PRESETNAME choices:
%     'figure8'   - Chenciner-Montgomery equal-mass figure-8 orbit.
%     'lagrange'  - Near-equilateral rotating setup (equal masses).
%     'euler'     - Collinear starting positions with transverse velocity.
%     'pythagorean' - Classic unequal-mass close-interaction setup.
%     'random'    - Randomized masses/positions/velocities with COM removal.
%
%   OPTS fields (all optional):
%     .G         gravitational constant (default 1)
%     .tspan     [t0 tf] time interval (default [0 40])
%     .eps2      softening^2 to avoid singularities (default 1e-8)
%     .nPoints   number of output time points (default 4000)
%     .plotTraj  true/false, plot trajectories (default true)
%     .animate   true/false, animate bodies (default true)
%     .seed      random seed for 'random' preset (default 42)
%
%   The function returns RESULT with fields:
%     .t, .y, .preset, .masses, .initialState, .energy, .Lz
%
%   Example:
%     result = three_body_simulation('figure8');
%     result = three_body_simulation('random', struct('seed', 7, ...
%                'animate', false, 'plotTraj', false));

    if nargin < 1 || isempty(presetName)
        presetName = 'figure8';
    end
    if nargin < 2
        opts = struct();
    end

    opts = applyDefaults(opts);
    preset = getInitialCondition(presetName, opts);

    y0 = [preset.r0(:); preset.v0(:)];
    tEval = linspace(opts.tspan(1), opts.tspan(2), opts.nPoints);

    odeOpts = odeset('RelTol', 1e-10, 'AbsTol', 1e-12);
    [t, y] = ode45(@(t, y) threeBodyODE(t, y, opts.G, preset.masses, opts.eps2), ...
                   tEval, y0, odeOpts);

    [energy, Lz] = diagnostics(y, opts.G, preset.masses, opts.eps2);

    if opts.plotTraj
        plotTrajectories(t, y, preset);
    end

    if opts.animate
        animateTrajectories(t, y, preset);
    end

    result = struct();
    result.t = t;
    result.y = y;
    result.preset = preset.name;
    result.masses = preset.masses;
    result.initialState = y0;
    result.energy = energy;
    result.Lz = Lz;
end

function opts = applyDefaults(opts)
    defaults = struct( ...
        'G', 1.0, ...
        'tspan', [0 40], ...
        'eps2', 1e-8, ...
        'nPoints', 4000, ...
        'plotTraj', true, ...
        'animate', true, ...
        'seed', 42);

    f = fieldnames(defaults);
    for k = 1:numel(f)
        if ~isfield(opts, f{k}) || isempty(opts.(f{k}))
            opts.(f{k}) = defaults.(f{k});
        end
    end
end

function preset = getInitialCondition(name, opts)
    key = lower(strtrim(name));

    switch key
        case 'figure8'
            % Chenciner-Montgomery figure-8 values (equal masses).
            r1 = [-0.97000436,  0.24308753];
            r2 = [ 0.97000436, -0.24308753];
            r3 = [ 0.0,         0.0       ];

            v1 = [ 0.4662036850,  0.4323657300];
            v2 = [ 0.4662036850,  0.4323657300];
            v3 = [-0.93240737,   -0.86473146  ];

            masses = [1; 1; 1];
            preset = buildPreset('figure8', masses, [r1; r2; r3], [v1; v2; v3]);

        case 'lagrange'
            % Equal masses at triangle vertices with near-rotational velocity.
            masses = [1; 1; 1];
            r0 = [0, 1; -sqrt(3)/2, -1/2; sqrt(3)/2, -1/2];
            w = 0.9;
            v0 = [ -w*r0(:,2), w*r0(:,1) ];
            preset = buildPreset('lagrange', masses, r0, v0);

        case 'euler'
            % Collinear initial positions, transverse velocities.
            masses = [1; 1; 1];
            r0 = [-1, 0; 0, 0; 1, 0];
            v0 = [0, 0.35; 0, -0.70; 0, 0.35];
            preset = buildPreset('euler', masses, r0, v0);

        case 'pythagorean'
            % Classic unequal-mass setup leading to strong scattering.
            masses = [3; 4; 5];
            r0 = [1, 3; -2, -1; 1, -1];
            v0 = zeros(3, 2);
            preset = buildPreset('pythagorean', masses, r0, v0);

        case 'random'
            rng(opts.seed);
            masses = 0.5 + 2.0*rand(3,1);
            r0 = -1 + 2*rand(3,2);
            v0 = -0.6 + 1.2*rand(3,2);
            preset = buildPreset('random', masses, r0, v0);

        otherwise
            error(['Unknown preset "', name, '". Use figure8, lagrange, euler, ', ...
                   'pythagorean, or random.']);
    end

    [preset.r0, preset.v0] = removeCenterOfMassDrift(preset.r0, preset.v0, preset.masses);
end

function preset = buildPreset(name, masses, r0, v0)
    preset = struct('name', name, 'masses', masses(:), 'r0', r0, 'v0', v0);
end

function [r, v] = removeCenterOfMassDrift(r, v, m)
    M = sum(m);
    rCom = (m.' * r) / M;
    vCom = (m.' * v) / M;

    r = r - rCom;
    v = v - vCom;
end

function dydt = threeBodyODE(~, y, G, m, eps2)
    r = reshape(y(1:6), [3, 2]);
    v = reshape(y(7:12), [3, 2]);

    a = zeros(3,2);
    for i = 1:3
        for j = 1:3
            if i == j
                continue;
            end
            rij = r(j,:) - r(i,:);
            d3 = (dot(rij, rij) + eps2)^(3/2);
            a(i,:) = a(i,:) + G * m(j) * rij / d3;
        end
    end

    dydt = [v(:); a(:)];
end

function [E, Lz] = diagnostics(y, G, m, eps2)
    n = size(y,1);
    E = zeros(n,1);
    Lz = zeros(n,1);

    for k = 1:n
        r = reshape(y(k,1:6), [3,2]);
        v = reshape(y(k,7:12), [3,2]);

        % Kinetic energy
        T = 0;
        for i = 1:3
            T = T + 0.5*m(i)*dot(v(i,:), v(i,:));
        end

        % Potential energy
        U = 0;
        for i = 1:2
            for j = i+1:3
                rij = r(j,:) - r(i,:);
                dij = sqrt(dot(rij, rij) + eps2);
                U = U - G * m(i) * m(j) / dij;
            end
        end

        E(k) = T + U;

        % z-component of angular momentum in 2D
        L = 0;
        for i = 1:3
            L = L + m(i) * (r(i,1)*v(i,2) - r(i,2)*v(i,1));
        end
        Lz(k) = L;
    end
end

function plotTrajectories(~, y, preset)
    r = y(:,1:6);
    x1 = r(:,1); y1 = r(:,2);
    x2 = r(:,3); y2 = r(:,4);
    x3 = r(:,5); y3 = r(:,6);

    figure('Color','w');
    plot(x1, y1, 'r-', 'LineWidth', 1.2); hold on;
    plot(x2, y2, 'g-', 'LineWidth', 1.2);
    plot(x3, y3, 'b-', 'LineWidth', 1.2);

    plot(x1(1), y1(1), 'ro', 'MarkerFaceColor','r');
    plot(x2(1), y2(1), 'go', 'MarkerFaceColor','g');
    plot(x3(1), y3(1), 'bo', 'MarkerFaceColor','b');

    xlabel('x'); ylabel('y');
    title(['Three-body trajectories: ', preset.name]);
    legend('Body 1', 'Body 2', 'Body 3', 'Location', 'best');
    axis equal; grid on;
end

function animateTrajectories(~, y, preset)
    r = y(:,1:6);
    x1 = r(:,1); y1 = r(:,2);
    x2 = r(:,3); y2 = r(:,4);
    x3 = r(:,5); y3 = r(:,6);

    figure('Color','w');
    axis equal; hold on; grid on;
    title(['Three-body animation: ', preset.name]);
    xlabel('x'); ylabel('y');

    allX = [x1; x2; x3];
    allY = [y1; y2; y3];
    span = max([range(allX), range(allY)]);
    if span == 0
        span = 1;
    end
    margin = 0.15 * span;
    xlim([min(allX)-margin, max(allX)+margin]);
    ylim([min(allY)-margin, max(allY)+margin]);

    tr1 = animatedline('Color', 'r', 'LineWidth', 1.0);
    tr2 = animatedline('Color', 'g', 'LineWidth', 1.0);
    tr3 = animatedline('Color', 'b', 'LineWidth', 1.0);

    p1 = plot(x1(1), y1(1), 'ro', 'MarkerFaceColor', 'r', 'MarkerSize', 7);
    p2 = plot(x2(1), y2(1), 'go', 'MarkerFaceColor', 'g', 'MarkerSize', 7);
    p3 = plot(x3(1), y3(1), 'bo', 'MarkerFaceColor', 'b', 'MarkerSize', 7);

    n = size(y,1);
    step = max(1, floor(n / 1200));
    for k = 1:step:n
        addpoints(tr1, x1(k), y1(k));
        addpoints(tr2, x2(k), y2(k));
        addpoints(tr3, x3(k), y3(k));

        set(p1, 'XData', x1(k), 'YData', y1(k));
        set(p2, 'XData', x2(k), 'YData', y2(k));
        set(p3, 'XData', x3(k), 'YData', y3(k));

        drawnow limitrate;
    end
end
