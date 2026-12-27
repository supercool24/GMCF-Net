function plot_fig6(data_file, out_dir)
root = fileparts(mfilename('fullpath'));
if nargin < 1 || strlength(string(data_file)) == 0
    data_file = fullfile(root, 'results', 'fig6_data.mat');
end
if nargin < 2 || strlength(string(out_dir)) == 0
    out_dir = fullfile(root, 'figures');
end
if ~isfolder(out_dir)
    mkdir(out_dir);
end

S = load(data_file);
truth = double(S.truth);
predicted = double(S.predicted);
frame_count = size(truth, 1);
station_counts = double(S.station_counts(:))';
assert(numel(station_counts) == 2 && size(predicted, 2) == 2);
sample_index = (1:frame_count)';

figure_width = 11.4;
figure_height = 10.2;
fig = figure('Color', 'w', 'Visible', 'off', ...
    'Units', 'inches', 'Position', [1 1 figure_width figure_height], ...
    'PaperUnits', 'inches', 'PaperSize', [figure_width figure_height], ...
    'PaperPosition', [0 0 figure_width figure_height], ...
    'PaperPositionMode', 'manual', 'NumberTitle', 'off');
tiledlayout(fig, 2, 2, 'TileSpacing', 'compact', 'Padding', 'compact');

colors = [1.00 0.00 0.00;
          0.00 0.20 1.00;
          0.00 0.55 0.10];
markers = {'o', 'd', '^'};
text_color = [0.15 0.15 0.15];
titles = {'(a) GMCF-Net, N_s=10', '(b) GMCF-Net, N_s=6', ...
          '(c) GMCF-Net, N_s=10', '(d) GMCF-Net, N_s=6'};

for axis_index = 1:2
    axis_name = char('x' + axis_index - 1);
    for column = 1:2
        panel = (axis_index - 1) * 2 + column;
        ax = nexttile(panel);
        hold(ax, 'on');
        handles = gobjects(1, 6);
        labels = strings(1, 6);
        for source = 1:3
            handles(2 * source - 1) = plot(ax, sample_index, ...
                truth(:, source, axis_index), '-', 'Color', colors(source, :), ...
                'LineWidth', 1.55);
            labels(2 * source - 1) = sprintf('$%s_{%d}$', axis_name, source);
            estimate = reshape(predicted(:, column, source, axis_index), [], 1);
            handles(2 * source) = plot(ax, sample_index, estimate, markers{source}, ...
                'Color', colors(source, :), 'MarkerFaceColor', 'none', ...
                'LineStyle', 'none', 'MarkerSize', 4.4, 'LineWidth', 1.05);
            labels(2 * source) = sprintf('$\\hat{%s}_{%d}$', axis_name, source);
        end
        hold(ax, 'off');

        title(ax, titles{panel}, 'Interpreter', 'tex', ...
            'FontName', 'Times New Roman', 'FontSize', 15, ...
            'FontWeight', 'normal', 'Color', text_color);
        xlabel(ax, 'Sample index', 'FontName', 'Times New Roman', ...
            'FontSize', 13.5, 'Color', text_color);
        ylabel(ax, sprintf('%s coordinate (m)', axis_name), ...
            'FontName', 'Times New Roman', 'FontSize', 13.5, 'Color', text_color);
        set(ax, 'XLim', [1 frame_count], 'XTick', 10:10:frame_count, ...
            'YLim', [235 280], 'YTick', 235:5:280, ...
            'Box', 'on', 'TickDir', 'in', 'LineWidth', 1.0, ...
            'FontName', 'Times New Roman', 'FontSize', 12, ...
            'XColor', text_color, 'YColor', text_color, ...
            'XMinorTick', 'off', 'YMinorTick', 'off', 'Layer', 'bottom');
        grid(ax, 'on');
        ax.GridLineStyle = '-';
        ax.GridColor = text_color;
        ax.GridAlpha = 0.28;
        ax.Title.FontWeight = 'normal';

        if axis_index == 1
            order = 1:6;
            legend(ax, handles(order), cellstr(labels(order)), ...
                'Location', 'southeast', 'Interpreter', 'latex', ...
                'FontName', 'Times New Roman', 'FontSize', 11.5, ...
                'NumColumns', 1, 'Box', 'on', 'Color', 'w');
        else
            order = [1 3 5 2 4 6];
            legend(ax, handles(order), cellstr(labels(order)), ...
                'Location', 'northwest', 'Interpreter', 'latex', ...
                'FontName', 'Times New Roman', 'FontSize', 11.5, ...
                'NumColumns', 2, 'Box', 'on', 'Color', 'w');
        end
    end
end

drawnow;
exportgraphics(fig, fullfile(out_dir, 'fig6.png'), ...
    'Resolution', 300, 'BackgroundColor', 'white');
exportgraphics(fig, fullfile(out_dir, 'fig6.pdf'), ...
    'ContentType', 'vector', 'BackgroundColor', 'white');
savefig(fig, fullfile(out_dir, 'fig6.fig'));
close(fig);
fprintf('Saved Fig. 6 to %s\n', out_dir);
end
